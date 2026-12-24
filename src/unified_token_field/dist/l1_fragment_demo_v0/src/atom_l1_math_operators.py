# -*- coding: utf-8 -*-
"""L1 partial: rendered math operator glyph -> math operator atom.
Standalone recognizer; font-holdout; partial L1 only; no release."""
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
    size = int(rng.integers(18, 29))
    font = ImageFont.truetype(os.path.join(FONT_DIR, path), size)
    x = int(rng.integers(2, 10)); y = int(rng.integers(2, 9))
    d.text((x, y), sym, font=font, fill=0)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return a


def make_split(fonts, rng):
    xs, ys = [], []
    for fi, f in enumerate(fonts):
        for ci, sym in enumerate(SYMBOLS):
            for _ in range(PER_FONT_CLASS):
                xs.append(render(f, sym, rng)); ys.append(ci)
    X = torch.tensor(np.stack(xs).reshape(len(xs), -1))
    y = torch.tensor(ys)
    return X, y


def main():
    torch.set_num_threads(4); t0 = time.time()
    rng = np.random.default_rng(20262810)
    Xtr, ytr = make_split(FONTS_TRAIN, rng)
    Xho, yho = make_split(FONTS_HOLD, rng)
    res = {"prereg": "atom_l1_math_operators_preregistration.md", "seeds": SEEDS,
           "symbols": SYMBOLS, "train_fonts": FONTS_TRAIN, "holdout_fonts": FONTS_HOLD,
           "n_train": len(Xtr), "n_holdout": len(Xho),
           "criterion": "holdout acc mean >= .90 and every seed >= .85; no NaN",
           "scope": "L1 partial only: operator glyph -> operator atom; no digits/laws, no atom->image, not unified field",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng2 = np.random.default_rng(seed)
        model = nn.Sequential(nn.Linear(1024, 128), nn.GELU(), nn.Linear(128, 5))
        # modest training; font holdout is the test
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
               "train_acc": round(tr, 4), "holdout_acc": round(ho, 4),
               "n_train": len(Xtr), "n_holdout": len(Xho)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_holdout"] = round(float(np.mean([r["holdout_acc"] for r in res["runs"]])), 4)
    res["mean_train"] = round(float(np.mean([r["train_acc"] for r in res["runs"]])), 4)
    res["passed"] = bool(res["mean_holdout"] >= .90 and min(r["holdout_acc"] for r in res["runs"]) >= .85)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 partial rendered operator glyph -> operator atom recognition; font-holdout; "
                   "standalone MLP; not full L1/not math ability/not unified field; no release.")
    open(os.path.join(HERE, "atom_l1_math_operators_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
