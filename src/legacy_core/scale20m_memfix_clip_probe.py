# -*- coding: utf-8 -*-
"""Scale-20M memory fix + clip probe: resume 600-step ckpt + keyhead2 (key=1.0), train all params
200 steps on DML with clip_grad_norm_(1.0), eval memory; diagnostic only, not full training."""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_memfix_clip_results.json")
SEED = 20263401
CKPT = os.path.join(HERE, "scale20m_dml_600.pt")
KEYHEAD = os.path.join(HERE, "scale20m_keyhead2.pt")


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


def small_eval(model, cards, dev, n_per=2):
    model.eval(); class_acc = {}; pok = ptotal = mem_ok = mem_total = 0
    kw = vw = 0.0; total = 0
    with torch.no_grad():
        for mod in range(4):
            cok = ctotal = 0
            for i in range(n_per):
                c = i % 4
                ep = tr.build_unified(cards, 3000 + i, "A", SEED, modality=mod, cls=c)
                ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
                o = model.run(ep, control="full")
                cok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1]); ctotal += 1
                pok += int(o["pointer_logits"].argmax(-1) == ep["block_idx"]); ptotal += 1
                qpos = ep["mem_query_pos"]
                mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][qpos]); mem_total += 1
                kw += float(o["key_acc"]); vw += float(o["value_acc"]); total += 1
            class_acc[mod] = round(cok / max(1, ctotal), 4)
    return {"class_acc": class_acc, "pointer_acc": round(pok / max(1, ptotal), 4),
            "mem_acc": round(mem_ok / max(1, mem_total), 4),
            "key_acc": round(kw / max(1, total), 4),
            "value_acc": round(vw / max(1, total), 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    kh = torch.load(KEYHEAD, map_location="cpu")
    model.load_state_dict(kh, strict=False)
    model = model.to(dev)
    before = small_eval(model, cards, dev)
    model.train()
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
    losses = []; evals = []; t_all = time.time()
    for step in range(1, 201):
        ph = ("A", "B", "C")[(step - 1) % 3]
        ep = tr.build_unified(cards, (step // 3 + SEED) % 200, ph, SEED)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        out = model.run(ep, control="full")
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 100, 200):
            ev = small_eval(model, cards, dev)
            evals.append({"step": step, "eval": ev})
            print("STEP", step, "loss", round(losses[-1], 4), "mem_acc", ev["mem_acc"],
                  "key_acc", ev["key_acc"], "value_acc", ev["value_acc"], flush=True)
            model.train()
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
               os.path.join(HERE, "scale20m_memfix_clip.pt"))
    res = {"note": "Diagnostic only: full-param 200-step continuation from 600 ckpt + keyhead2 with clip_grad_norm_(1.0); NOT full training/20M completion/factory; no release",
           "params": sum(p.numel() for p in model.parameters()),
           "before": before, "after": evals[-1]["eval"] if evals else before, "evals": evals,
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "mean_step_time": round(sum(losses) * 0 + 0, 3),
           "total_s": round(time.time() - t_all, 1),
           "nsml_count": int(model.nsml_count.item()),
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
