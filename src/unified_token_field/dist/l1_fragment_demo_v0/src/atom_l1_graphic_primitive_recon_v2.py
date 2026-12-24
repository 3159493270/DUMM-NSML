# -*- coding: utf-8 -*-
"""L1 partial atom->raw v2: 6 graphic primitive atoms -> 32x32 image;
threshold corrected to .06/.07; standalone decoder; not unified field; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from atom_l1_graphic_primitives import render, CLASSES
SEEDS = [20262951, 20262952, 20262953]


class GraphicDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Embedding(6, 16), nn.Linear(16, 128), nn.GELU(),
                                 nn.Linear(128, 1024), nn.Sigmoid())

    def forward(self, y):
        return self.net(y).reshape(-1, 32, 32)

    def count(self):
        return sum(p.numel() for p in self.parameters())


def main():
    torch.set_num_threads(4); t0 = time.time()
    rng = np.random.default_rng(20262950)
    xs, ys = [], []
    for ci, cls in enumerate(CLASSES):
        for _ in range(200):
            xs.append(render(cls, rng)); ys.append(ci)
    X = torch.tensor(np.stack(xs)[:, None]); y = torch.tensor(ys)
    p = np.random.default_rng(20262950).permutation(len(X)); ntr = int(len(X) * .7)
    tr, ho = p[:ntr], p[ntr:]
    res = {"prereg": "atom_l1_graphic_primitive_recon_v2_preregistration.md", "seeds": SEEDS,
           "classes": CLASSES, "n_train": int(len(tr)), "n_holdout": int(len(ho)),
           "criterion": "holdout MSE mean <= .06 and every seed <= .07",
           "scope": "L1 partial atom->raw only: 6 synthetic graphic primitives; standalone decoder, not unified field",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = GraphicDecoder(); opt = torch.optim.Adam(model.parameters(), lr=.001)
        for ep in range(100):
            model.train(); order = tr[torch.randperm(len(tr)).numpy()]
            for i in range(0, len(order), 64):
                idx = order[i:i + 64]
                loss = F.mse_loss(model(y[idx]), X[idx].squeeze(1))
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            mse = float(((model(y[ho]) - X[ho].squeeze(1)) ** 2).mean())
        means = []
        for c in range(6):
            means.append(X[tr][y[tr] == c].mean(0).squeeze(0))
        base = float(((torch.stack(means)[y[ho]] - X[ho].squeeze(1)) ** 2).mean())
        row = {"seed": seed, "params": model.count(), "holdout_mse": round(mse, 6),
               "baseline_class_mean_mse": round(base, 6)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_holdout_mse"] = round(float(np.mean([r["holdout_mse"] for r in res["runs"]])), 6)
    res["passed"] = bool(res["mean_holdout_mse"] <= .06 and max(r["holdout_mse"] for r in res["runs"]) <= .07)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = "L1 partial graphic primitive atom->raw; class-mean baseline reported; standalone, not unified field; no release."
    open(os.path.join(HERE, "atom_l1_graphic_primitive_recon_v2_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
