# -*- coding: utf-8 -*-
"""L1 partial: raw 8x8 handwritten digit image -> math digit atom 0..9.
Standalone recognizer, not the unified field; partial L1 only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20262801, 20262802, 20262803]


def main():
    torch.set_num_threads(4); t0 = time.time()
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X.astype(np.float32) / 16.0)
    y = torch.tensor(y.astype(np.int64))
    res = {"prereg": "atom_l1_math_digits_preregistration.md", "seeds": SEEDS,
           "dataset": "sklearn.datasets.load_digits (8x8 raw pixels, 0..9)",
           "n": len(X), "split": "70% train / 30% holdout (fixed per seed)",
           "criterion": "holdout acc mean >= .95 and every seed >= .93; no NaN",
           "scope": "L1 partial only: raw digit image -> digit atom; no operators/laws, no atom->image, not full L1",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X)); ntr = int(len(X) * 0.7)
        tr, ho = perm[:ntr], perm[ntr:]
        model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 10))
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for ep in range(100):
            model.train(); order = tr[rng.permutation(len(tr))]
            for i in range(0, len(order), 64):
                idx = order[i:i + 64]
                xb, yb = X[idx], y[idx]
                loss = F.cross_entropy(model(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(X[ho]).argmax(-1)
            acc = float((pred == y[ho]).float().mean())
            train_acc = float((model(X[tr]).argmax(-1) == y[tr]).float().mean())
        row = {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
               "train_acc": round(train_acc, 4), "holdout_acc": round(acc, 4),
               "n_train": int(len(tr)), "n_holdout": int(len(ho))}
        res["runs"].append(row)
        print("SEED", row, flush=True)
    res["mean_holdout"] = round(float(np.mean([r["holdout_acc"] for r in res["runs"]])), 4)
    res["mean_train"] = round(float(np.mean([r["train_acc"] for r in res["runs"]])), 4)
    res["passed"] = bool(res["mean_holdout"] >= .95 and min(r["holdout_acc"] for r in res["runs"]) >= .93)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 partial raw handwritten digit -> digit atom recognition; standalone MLP; "
                   "not full L1/not math ability/not unified field; no release.")
    open(os.path.join(HERE, "atom_l1_math_digits_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
