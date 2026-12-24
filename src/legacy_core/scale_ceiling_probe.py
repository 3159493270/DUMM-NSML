# -*- coding: utf-8 -*-
"""Scale ceiling probe: T3U-NSML-R2 + DGRU one forward/backward at d=2560/3584/5800
on 6800XT DirectML. No training, no capability claim, not 500M completion/release."""
import gc, json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
DS = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [2560, 3584, 5800]
OUT = os.path.join(HERE, f"scale_ceiling_results_{DS[0]}.json" if len(DS) == 1 else "scale_ceiling_results.json")


class DGRU(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.D = g.hidden_size
        self.weight_ih = nn.Parameter(g.weight_ih_l0.detach().clone())
        self.weight_hh = nn.Parameter(g.weight_hh_l0.detach().clone())
        self.bias_ih = nn.Parameter(g.bias_ih_l0.detach().clone())
        self.bias_hh = nn.Parameter(g.bias_hh_l0.detach().clone())

    def forward(self, x):
        B, L, D = x.shape
        h = torch.zeros(B, self.D, device=x.device, dtype=x.dtype)
        out = []
        for t in range(L):
            gi = F.linear(x[:, t, :], self.weight_ih, self.bias_ih)
            gh = F.linear(h, self.weight_hh, self.bias_hh)
            r = torch.sigmoid(gi[:, :D] + gh[:, :D])
            z = torch.sigmoid(gi[:, D:2 * D] + gh[:, D:2 * D])
            n = torch.tanh(gi[:, 2 * D:] + r * gh[:, 2 * D:])
            h = (1 - z) * n + z * h
            out.append(h)
        return torch.stack(out, 1), None


def main():
    torch.set_num_threads(6)
    dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for d in DS:
        N.D = d
        torch.manual_seed(1)
        t0 = time.time()
        m = tr.T3U(); total = sum(p.numel() for p in m.parameters())
        m.gru = DGRU(m.gru)
        build_s = time.time() - t0
        t0 = time.time(); m = m.to(dev); to_s = time.time() - t0
        ep = tr.build_unified(cards, 0, "A", 1)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        m.train()
        t0 = time.time(); o = m.run(ep, control="full"); fwd_s = time.time() - t0
        loss = o["class_loss"] + o["mem_loss"] + o["key_loss"] + o["value_loss"]
        t0 = time.time(); loss.backward(); bwd_s = time.time() - t0
        grads = None; grads_err = None
        try:
            grads = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
        except Exception as e:
            grads_err = type(e).__name__ + ": " + str(e)[:160]
        row = {"d": d, "params": total, "build_s": round(build_s, 2), "to_dml_s": round(to_s, 2),
               "forward_s": round(fwd_s, 2), "backward_s": round(bwd_s, 2),
               "loss_finite": bool(torch.isfinite(loss).item()), "grads_finite": grads,
               "grads_error": grads_err, "loss": round(float(loss.item()), 4)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del m, o, loss; gc.collect()
    res = {"note": "Scale ceiling probe: one forward/backward only; not training/capability/500M completion/release",
           "device": dml.device_name(0) if hasattr(dml, "device_name") else "dml",
           "rows": rows, "passed": all(r["loss_finite"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
