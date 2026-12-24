# -*- coding: utf-8 -*-
"""L1 partial atom->raw: 20 grapheme atoms -> 32x32 rendered glyph image;
standalone conditional decoder; not unified field; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from atom_l1_language_graphemes import load_graphemes, render, FONTS_TRAIN, FONTS_HOLD
SEEDS = [20262941, 20262942, 20262943]
PER = 30


class GlyphDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Embedding(20, 16), nn.Linear(16, 128), nn.GELU(),
                                 nn.Linear(128, 1024), nn.Sigmoid())

    def forward(self, y):
        return self.net(y).reshape(-1, 32, 32)

    def count(self):
        return sum(p.numel() for p in self.parameters())


def make(fonts, chars, rng):
    xs, ys = [], []
    for f in fonts:
        for ci, ch in enumerate(chars):
            for _ in range(PER):
                xs.append(render(f, ch, rng)); ys.append(ci)
    return torch.tensor(np.stack(xs)[:, None]), torch.tensor(ys)


def main():
    torch.set_num_threads(4); t0 = time.time()
    chars = load_graphemes(); rng = np.random.default_rng(20262940)
    Xtr, ytr = make(FONTS_TRAIN, chars, rng); Xho, yho = make(FONTS_HOLD, chars, rng)
    res = {"prereg": "atom_l1_language_grapheme_recon_preregistration.md", "seeds": SEEDS,
           "n_graphemes": len(chars), "n_train": len(Xtr), "n_holdout": len(Xho),
           "criterion": "holdout MSE mean <= .06 and every seed <= .07",
           "scope": "L1 partial atom->raw only: 20 graphemes; standalone decoder, not unified field; no phonology/grammar/meaning/native",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = GlyphDecoder(); opt = torch.optim.Adam(model.parameters(), lr=.001)
        for ep in range(100):
            model.train(); order = torch.randperm(len(Xtr))
            for i in range(0, len(order), 64):
                idx = order[i:i + 64]
                loss = F.mse_loss(model(ytr[idx]), Xtr[idx].squeeze(1))
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            mse = float(((model(yho) - Xho.squeeze(1)) ** 2).mean())
        means = []
        for c in range(len(chars)):
            means.append(Xtr[ytr == c].mean(0).squeeze(0))
        means = torch.stack(means)
        base = float(((means[yho] - Xho.squeeze(1)) ** 2).mean())
        row = {"seed": seed, "params": model.count(), "holdout_mse": round(mse, 6),
               "baseline_class_mean_mse": round(base, 6)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_holdout_mse"] = round(float(np.mean([r["holdout_mse"] for r in res["runs"]])), 6)
    res["passed"] = bool(res["mean_holdout_mse"] <= .06 and max(r["holdout_mse"] for r in res["runs"]) <= .07)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = "L1 partial grapheme atom->raw; class-mean baseline reported; standalone, not unified field; no release."
    open(os.path.join(HERE, "atom_l1_language_grapheme_recon_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
