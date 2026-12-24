# -*- coding: utf-8 -*-
"""L1 partial: rendered graphic primitive image -> graphic primitive atom
(point/line/curve/fill/layer/transform); synthetic; standalone CNN; no release."""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20262861, 20262862, 20262863]
CLASSES = ["point", "line", "curve", "fill", "layer", "transform"]
N_PER_CLASS = 200


def render(cls, rng):
    img = Image.new("L", (32, 32), 255)
    d = ImageDraw.Draw(img)
    if cls == "point":
        x, y, r = int(rng.integers(8, 24)), int(rng.integers(8, 24)), int(rng.integers(2, 5))
        d.ellipse((x-r, y-r, x+r, y+r), fill=0)
    elif cls == "line":
        pts = [int(rng.integers(2, 30)), int(rng.integers(2, 30)), int(rng.integers(2, 30)), int(rng.integers(2, 30))]
        d.line(pts, fill=0, width=int(rng.integers(1, 3)))
    elif cls == "curve":
        x, y = int(rng.integers(2, 14)), int(rng.integers(2, 14))
        d.arc((x, y, x + int(rng.integers(10, 18)), y + int(rng.integers(10, 18))),
              int(rng.integers(0, 180)), int(rng.integers(180, 360)), fill=0, width=int(rng.integers(1, 3)))
    elif cls == "fill":
        x, y = int(rng.integers(3, 16)), int(rng.integers(3, 16))
        d.rectangle((x, y, x + int(rng.integers(8, 15)), y + int(rng.integers(8, 15))), fill=0)
    elif cls == "layer":
        for g in (0, 110):
            x, y = int(rng.integers(2, 14)), int(rng.integers(2, 14))
            d.rectangle((x, y, x + int(rng.integers(10, 16)), y + int(rng.integers(10, 16))), fill=g)
    else:  # transform: rotated rectangle
        cx, cy = int(rng.integers(12, 20)), int(rng.integers(12, 20))
        ang = float(rng.uniform(0, math.pi))
        w, h = float(rng.uniform(8, 15)), float(rng.uniform(5, 12))
        pts = []
        for dx, dy in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)):
            pts.append((cx + dx*math.cos(ang) - dy*math.sin(ang),
                        cy + dx*math.sin(ang) + dy*math.cos(ang)))
        d.polygon(pts, fill=0)
    return np.asarray(img, dtype=np.float32) / 255.0


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.GELU(), nn.Linear(128, len(CLASSES)))

    def forward(self, x):
        return self.net(x)


def main():
    torch.set_num_threads(4); t0 = time.time()
    rng = np.random.default_rng(20262860)
    xs, ys = [], []
    for ci, cls in enumerate(CLASSES):
        for _ in range(N_PER_CLASS):
            xs.append(render(cls, rng)); ys.append(ci)
    X = torch.tensor(np.stack(xs)[:, None, :, :]); y = torch.tensor(ys)
    perm = np.random.default_rng(20262860).permutation(len(X))
    ntr = int(len(X) * .7); tr, ho = perm[:ntr], perm[ntr:]
    res = {"prereg": "atom_l1_graphic_primitives_preregistration.md", "seeds": SEEDS,
           "classes": CLASSES, "n": len(X), "n_train": int(len(tr)), "n_holdout": int(len(ho)),
           "criterion": "holdout acc mean >= .90 and every seed >= .85; no NaN",
           "scope": "L1 partial only: synthetic rendered 6 graphic primitives; not real graphic, no atom->image, not unified field",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = SmallCNN(); opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for ep in range(100):
            model.train(); order = tr[torch.randperm(len(tr)).numpy()]
            for i in range(0, len(order), 64):
                ii = order[i:i + 64]
                loss = F.cross_entropy(model(X[ii]), y[ii])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tr_acc = float((model(X[tr]).argmax(-1) == y[tr]).float().mean())
            ho_acc = float((model(X[ho]).argmax(-1) == y[ho]).float().mean())
        row = {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
               "train_acc": round(tr_acc, 4), "holdout_acc": round(ho_acc, 4)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_holdout"] = round(float(np.mean([r["holdout_acc"] for r in res["runs"]])), 4)
    res["mean_train"] = round(float(np.mean([r["train_acc"] for r in res["runs"]])), 4)
    res["passed"] = bool(res["mean_holdout"] >= .90 and min(r["holdout_acc"] for r in res["runs"]) >= .85)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 partial synthetic graphic primitive image -> primitive atom; standalone CNN; "
                   "not full L1/not graphic understanding/not unified field; no release.")
    open(os.path.join(HERE, "atom_l1_graphic_primitives_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
