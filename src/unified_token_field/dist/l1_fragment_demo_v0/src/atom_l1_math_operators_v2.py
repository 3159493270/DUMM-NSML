# -*- coding: utf-8 -*-
"""L1 partial v2: centered rendered operator glyph -> operator atom with a
small CNN; font-holdout; partial L1 only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20262811, 20262812, 20262813]
SYMBOLS = ["+", "-", "*", "/", "="]
FONTS_TRAIN = ["arial.ttf", "times.ttf", "calibri.ttf"]
FONTS_HOLD = ["consola.ttf", "segoeui.ttf"]
FONT_DIR = r"C:\Windows\Fonts"
PER_FONT_CLASS = 40


def render(path, sym, rng):
    img = Image.new("L", (32, 32), 255)
    d = ImageDraw.Draw(img)
    size = int(rng.integers(20, 29))
    font = ImageFont.truetype(os.path.join(FONT_DIR, path), size)
    box = d.textbbox((0, 0), sym, font=font)
    w = box[2] - box[0]; h = box[3] - box[1]
    x = (32 - w) / 2 - box[0] + int(rng.integers(-1, 2))
    y = (32 - h) / 2 - box[1] + int(rng.integers(-1, 2))
    d.text((x, y), sym, font=font, fill=0)
    return np.asarray(img, dtype=np.float32) / 255.0


def make_split(fonts, rng):
    xs, ys = [], []
    for f in fonts:
        for ci, sym in enumerate(SYMBOLS):
            for _ in range(PER_FONT_CLASS):
                xs.append(render(f, sym, rng)); ys.append(ci)
    X = torch.tensor(np.stack(xs)[:, None, :, :])
    y = torch.tensor(ys)
    return X, y


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.GELU(), nn.Linear(128, 5))

    def forward(self, x):
        return self.net(x)


def main():
    torch.set_num_threads(4); t0 = time.time()
    rng = np.random.default_rng(20262810)
    Xtr, ytr = make_split(FONTS_TRAIN, rng)
    Xho, yho = make_split(FONTS_HOLD, rng)
    res = {"prereg": "atom_l1_math_operators_v2_preregistration.md", "seeds": SEEDS,
           "symbols": SYMBOLS, "train_fonts": FONTS_TRAIN, "holdout_fonts": FONTS_HOLD,
           "n_train": len(Xtr), "n_holdout": len(Xho),
           "criterion": "holdout acc mean >= .90 and every seed >= .85; no NaN",
           "v1_preserved": "atom_l1_math_operators_results.json",
           "scope": "L1 partial only: operator glyph -> operator atom; no digits/laws, no atom->image, not unified field",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = SmallCNN()
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for ep in range(100):
            model.train(); order = torch.randperm(len(Xtr))
            for i in range(0, len(order), 64):
                idx = order[i:i + 64]
                loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tr = float((model(Xtr).argmax(-1) == ytr).float().mean())
            ho = float((model(Xho).argmax(-1) == yho).float().mean())
        row = {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
               "train_acc": round(tr, 4), "holdout_acc": round(ho, 4)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_holdout"] = round(float(np.mean([r["holdout_acc"] for r in res["runs"]])), 4)
    res["mean_train"] = round(float(np.mean([r["train_acc"] for r in res["runs"]])), 4)
    res["passed"] = bool(res["mean_holdout"] >= .90 and min(r["holdout_acc"] for r in res["runs"]) >= .85)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 partial v2 centered operator glyph + small CNN; font-holdout; "
                   "not full L1/not math ability/not unified field; no release.")
    open(os.path.join(HERE, "atom_l1_math_operators_v2_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
