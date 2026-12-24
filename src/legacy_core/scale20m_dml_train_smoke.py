# -*- coding: utf-8 -*-
"""Scale-20M DirectML train-loop smoke: 26.8M T3U with custom DGRU on 6800XT/DML,
3 seeds x 20 optimizer steps. Not capability training / not full 20M.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_dml_train_results.json")
SEEDS = [20263201, 20263202, 20263203]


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
    N.D = 1280
    torch.set_num_threads(6)
    dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = tr.T3U()
        total = sum(p.numel() for p in model.parameters())
        model.gru = DGRU(model.gru)
        model = model.to(dev)
        slow_before = model.slow.detach().clone()
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        model.train()
        losses = []; times = []
        for step in range(1, 21):
            torch.manual_seed(seed + step)
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = tr.build_unified(cards, (step // 3 + seed) % 200, ph, seed)
            ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            t = time.time()
            out = model.run(ep, control="full")
            loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                    + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.item())); times.append(round(time.time() - t, 2))
        grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        slow_changed = not torch.equal(model.slow.detach().cpu(), slow_before.cpu())
        count = int(model.nsml_count.item())
        state_has = all(k in model.state_dict() for k in
                        ("nsml_pages", "nsml_count", "arc_q.weight", "arc_slot.weight", "arc_head.weight"))
        ok = (all(torch.isfinite(torch.tensor(losses)).tolist()) and grads_ok
              and slow_changed and count == 20 and state_has)
        row = {"seed": seed, "params": total, "loss_step1": losses[0], "loss_step20": losses[-1],
               "losses": [round(x, 4) for x in losses], "step_times": times,
               "mean_step_time": round(sum(times) / len(times), 2),
               "grads_finite": grads_ok, "slow_changed": slow_changed,
               "nsml_count": count, "state_has": state_has, "ok": ok}
        rows.append(row)
        print("SEED", seed, "params", total, "loss1", round(losses[0], 3),
              "loss20", round(losses[-1], 3), "mean_t", row["mean_step_time"],
              "shifts", slow_changed, "count", count, "ok", ok, flush=True)
    res = {"note": "Scale-20M DML train-loop smoke: 26.8M T3U + DGRU, 3 seeds x 20 Adam steps; not capability / not full 20M / not release",
           "device": dml.device_name(0) if hasattr(dml, "device_name") else "dml",
           "rows": rows, "passed": all(r["ok"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"],
                                "rows": [{k: r[k] for k in ("seed", "params", "loss_step1", "loss_step20", "mean_step_time", "ok")} for r in rows]},
                               ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
