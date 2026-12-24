# -*- coding: utf-8 -*-
"""native_r0l_3seed_mm_controls.py: 3-seed multimodal readout full vs dynoff control on R0j
checkpoints (frozen backbone; separate heads); no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2i_label_head as I
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0l_3seed_mm_controls_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def train_eval(m, seed, dyn_on):
    torch.manual_seed(seed); random.seed(seed); out = {}
    for mod in ("music", "video", "image"):
        tr = I.load(m, "train", mod); dv = I.load(m, "dev", mod)
        labels = sorted(set(l for _, l, _ in tr)); lid = {l: i for i, l in enumerate(labels)}
        X = torch.stack([J.hidden(m, p, dyn_on) for p, _, _ in tr]); Y = torch.tensor([lid[l] for _, l, _ in tr])
        head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        for _ in range(300):
            loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
        ex = 0
        with torch.no_grad():
            for p, want, _ in dv:
                got = labels[int(head(J.hidden(m, p, dyn_on)[None]).argmax(-1))]
                if got == want: ex += 1
        out[mod] = round(ex / max(1, len(dv)), 4)
    out["mean"] = round(sum(out[k] for k in ("music", "video", "image")) / 3, 4)
    return out


def main():
    res = {"note": "R0l 3-seed multimodal readout full vs dynoff on R0j checkpoints; no comments posted", "runs": []}
    for seed in SEEDS:
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        full = train_eval(m, seed, True); off = train_eval(m, seed, False)
        run = {"seed": seed, "full": full, "dynoff": off, "active_neurons": int(m.dyn_active.sum())}
        res["runs"].append(run)
        print(seed, "full", full, "off", off, flush=True)
    res["mean_full"] = round(sum(r["full"]["mean"] for r in res["runs"]) / 3, 4)
    res["mean_dynoff"] = round(sum(r["dynoff"]["mean"] for r in res["runs"]) / 3, 4)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_full": res["mean_full"], "mean_dynoff": res["mean_dynoff"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
