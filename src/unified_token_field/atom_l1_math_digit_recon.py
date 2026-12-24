# -*- coding: utf-8 -*-
"""L1 partial atom->raw: digit atom 0..9 -> 8x8 image; standalone conditional
decoder; not unified-field backbone; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20262921, 20262922, 20262923]


class DigitDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Embedding(10, 16), nn.Linear(16, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.Sigmoid())

    def forward(self, y):
        return self.net(y).reshape(-1, 64)

    def count(self):
        return sum(p.numel() for p in self.parameters())


def main():
    torch.set_num_threads(4); t0 = time.time()
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X.astype(np.float32) / 16.0); y = torch.tensor(y.astype(np.int64))
    res = {"prereg": "atom_l1_math_digit_recon_preregistration.md", "seeds": SEEDS,
           "task": "digit atom 0..9 -> 8x8 raw image; conditional decoder",
           "criterion": "holdout MSE mean <= .05 and every seed <= .06",
           "scope": "L1 partial atom->raw only: digits; standalone decoder, not unified field; no operators/laws/language/graphic",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X)); ntr = int(len(X) * .7); tr, ho = perm[:ntr], perm[ntr:]
        # class-mean baseline on training split
        means = torch.stack([X[tr][y[tr] == c].mean(0) for c in range(10)])
        base_mse = float(((means[y[ho]] - X[ho]) ** 2).mean())
        model = DigitDecoder(); opt = torch.optim.Adam(model.parameters(), lr=.001)
        for ep in range(100):
            model.train(); order = tr[rng.permutation(len(tr))]
            for i in range(0, len(order), 64):
                idx = order[i:i + 64]
                loss = F.mse_loss(model(y[idx]), X[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            mse = float(((model(y[ho]) - X[ho]) ** 2).mean())
        row = {"seed": seed, "params": model.count(), "holdout_mse": round(mse, 6),
               "baseline_class_mean_mse": round(base_mse, 6)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_holdout_mse"] = round(float(np.mean([r["holdout_mse"] for r in res["runs"]])), 6)
    res["passed"] = bool(res["mean_holdout_mse"] <= .05 and max(r["holdout_mse"] for r in res["runs"]) <= .06)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 partial digit atom->raw decoder; class-mean baseline reported; standalone, not unified field; "
                   "no release.")
    open(os.path.join(HERE, "atom_l1_math_digit_recon_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
