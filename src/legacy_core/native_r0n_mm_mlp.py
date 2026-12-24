# -*- coding: utf-8 -*-
"""native_r0n_mm_mlp.py: R0n — multimodal label readout with a 2-layer MLP on frozen R0j
hidden (full+dynoff concatenated), 3 seeds; compare linear dynoff baseline .4182.
No backbone update, no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2i_label_head as I
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0n_mm_mlp_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def feat(m, p):
    return torch.cat([J.hidden(m, p, True), J.hidden(m, p, False)], 0)


def main():
    res = {"note": "R0n MLP multimodal readout on R0j 3 seeds (full+dynoff concat); no comments posted", "runs": []}
    for seed in SEEDS:
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        out = {"seed": seed, "head": {}}
        for mod in ("music", "video", "image"):
            torch.manual_seed(seed); random.seed(seed)
            tr = I.load(m, "train", mod); dv = I.load(m, "dev", mod)
            labels = sorted(set(l for _, l, _ in tr)); lid = {l: i for i, l in enumerate(labels)}
            X = torch.stack([feat(m, p) for p, _, _ in tr]); Y = torch.tensor([lid[l] for _, l, _ in tr])
            head = nn.Sequential(nn.Linear(2 * N.D, 64), nn.ReLU(), nn.Linear(64, len(labels)))
            opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-4)
            for _ in range(500):
                loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
            ex = 0
            with torch.no_grad():
                for p, want, _ in dv:
                    if labels[int(head(feat(m, p)[None]).argmax(-1))] == want: ex += 1
            out["head"][mod] = round(ex / max(1, len(dv)), 4)
        out["mean"] = round(sum(out["head"].values()) / 3, 4)
        res["runs"].append(out)
        print(seed, out, flush=True)
    vals = [r["mean"] for r in res["runs"]]; mu = sum(vals) / len(vals)
    res["summary"] = {"mean": round(mu, 4), "std": round((sum((x - mu) ** 2 for x in vals) / len(vals)) ** 0.5, 4),
                      "mean_by_mod": {mod: round(sum(r["head"][mod] for r in res["runs"]) / 3, 4) for mod in ("music", "video", "image")}}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
