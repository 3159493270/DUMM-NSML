# -*- coding: utf-8 -*-
"""native_r0m_mm_ensemble.py: R0m — on R0j 3-seed checkpoints, compare full / dynoff label
readout heads and their logit ensemble; no backbone update, no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2i_label_head as I
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0m_mm_ensemble_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def train_head(m, tr, dyn_on, seed):
    torch.manual_seed(seed); random.seed(seed)
    labels = sorted(set(l for _, l, _ in tr)); lid = {l: i for i, l in enumerate(labels)}
    X = torch.stack([J.hidden(m, p, dyn_on) for p, _, _ in tr]); Y = torch.tensor([lid[l] for _, l, _ in tr])
    head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(300):
        loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    return head, labels


def main():
    res = {"note": "R0m 3-seed multimodal readout full/dynoff/ensemble; frozen R0j; no comments posted", "runs": []}
    for seed in SEEDS:
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        out = {"seed": seed, "modalities": {}}
        for mod in ("music", "video", "image"):
            tr = I.load(m, "train", mod); dv = I.load(m, "dev", mod)
            hf, labels = train_head(m, tr, True, seed)
            ho, _ = train_head(m, tr, False, seed)
            def eval_mode(kind):
                ex = 0
                with torch.no_grad():
                    for p, want, _ in dv:
                        lf = hf(J.hidden(m, p, True)[None])[0]; lo = ho(J.hidden(m, p, False)[None])[0]
                        lg = lf if kind == "full" else lo if kind == "dynoff" else (lf + lo) / 2
                        if labels[int(lg.argmax())] == want: ex += 1
                return round(ex / max(1, len(dv)), 4)
            out["modalities"][mod] = {"full": eval_mode("full"), "dynoff": eval_mode("dynoff"), "ensemble": eval_mode("ensemble")}
        for k in ("full", "dynoff", "ensemble"):
            out[k + "_mean"] = round(sum(out["modalities"][mod][k] for mod in ("music", "video", "image")) / 3, 4)
        res["runs"].append(out)
        print(seed, {k: out[k + "_mean"] for k in ("full", "dynoff", "ensemble")}, flush=True)
    for k in ("full", "dynoff", "ensemble"):
        vals = [r[k + "_mean"] for r in res["runs"]]
        res.setdefault("summary", {})[k] = {"mean": round(sum(vals) / len(vals), 4),
                                            "std": round((sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals)) ** 0.5, 4)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
