# -*- coding: utf-8 -*-
"""L1 partial atom->raw: operator atom 0..4 -> 32x32 rendered image; standalone
conditional decoder; not unified field; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from atom_l1_math_operators_v2 import make_split, FONTS_TRAIN, FONTS_HOLD, SYMBOLS
SEEDS = [20262931, 20262932, 20262933]


class OpDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Embedding(5, 16), nn.Linear(16, 128), nn.GELU(),
                                 nn.Linear(128, 1024), nn.Sigmoid())

    def forward(self, y):
        return self.net(y).reshape(-1, 32, 32)

    def count(self):
        return sum(p.numel() for p in self.parameters())


def main():
    torch.set_num_threads(4); t0 = time.time()
    rng = np.random.default_rng(20262930)
    Xtr, ytr = make_split(FONTS_TRAIN, rng); Xho, yho = make_split(FONTS_HOLD, rng)
    Xtr = Xtr.float(); Xho = Xho.float()
    res = {"prereg": "atom_l1_math_operator_recon_preregistration.md", "seeds": SEEDS,
           "symbols": SYMBOLS, "n_train": len(Xtr), "n_holdout": len(Xho),
           "criterion": "holdout MSE mean <= .02 and every seed <= .025",
           "scope": "L1 partial atom->raw only: 5 operators; standalone decoder, not unified field; no laws/language/graphic",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = OpDecoder(); opt = torch.optim.Adam(model.parameters(), lr=.001)
        for ep in range(100):
            model.train(); order = torch.randperm(len(Xtr))
            for i in range(0, len(order), 64):
                idx = order[i:i + 64]
                loss = F.mse_loss(model(ytr[idx]), Xtr[idx].squeeze(1))
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            mse = float(((model(yho) - Xho.squeeze(1)) ** 2).mean())
        # class-mean baseline using train labels
        means = []
        for c in range(5):
            means.append(Xtr[ytr == c].mean(0).squeeze(0))
        means = torch.stack(means)
        base = float(((means[yho] - Xho.squeeze(1)) ** 2).mean())
        row = {"seed": seed, "params": model.count(), "holdout_mse": round(mse, 6),
               "baseline_class_mean_mse": round(base, 6)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_holdout_mse"] = round(float(np.mean([r["holdout_mse"] for r in res["runs"]])), 6)
    res["passed"] = bool(res["mean_holdout_mse"] <= .02 and max(r["holdout_mse"] for r in res["runs"]) <= .025)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 partial operator atom->raw; class-mean baseline reported; standalone, not unified field; no release.")
    open(os.path.join(HERE, "atom_l1_math_operator_recon_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
