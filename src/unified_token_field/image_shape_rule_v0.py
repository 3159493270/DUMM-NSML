# -*- coding: utf-8 -*-
"""Visual shape-identity / color-invariance rule field v0: raw 32x32 RGB
images of circle/square/triangle; pair target same shape; train colors
red/green/blue, test held-out yellow/cyan/magenta. No token vocab/captions."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [31, 32, 33]
SHAPES = ("circle", "square", "triangle")
TRAIN_COLORS = [(220, 40, 40), (40, 190, 70), (50, 80, 220)]
TEST_COLORS = [(230, 200, 30), (30, 200, 210), (200, 50, 200)]
SIZE = 32


def render(shape, color, rng):
    im = Image.new("RGB", (SIZE, SIZE), (0, 0, 0))
    d = ImageDraw.Draw(im)
    x = int(rng.integers(2, SIZE - 14)); y = int(rng.integers(2, SIZE - 14))
    if shape == "circle":
        d.ellipse([x, y, x + 12, y + 12], fill=color)
    elif shape == "square":
        d.rectangle([x, y, x + 12, y + 12], fill=color)
    else:
        d.polygon([(x + 6, y), (x, y + 12), (x + 12, y + 12)], fill=color)
    return np.asarray(im, dtype=np.float32) / 255.0


def make_pair(rng, colors, force_same=None):
    s1 = int(rng.integers(0, 3))
    same = int(rng.integers(0, 2)) if force_same is None else int(force_same)
    s2 = s1 if same else int((s1 + rng.integers(1, 3)) % 3)
    c1 = colors[int(rng.integers(0, len(colors)))]
    c2 = colors[int(rng.integers(0, len(colors)))]
    a = render(SHAPES[s1], c1, rng)
    b = render(SHAPES[s2], c2, rng)
    return a, b, same


def make_set(n, seed, colors):
    rng = np.random.default_rng(seed)
    a = []; b = []; y = []
    for _ in range(n):
        x, z, c = make_pair(rng, colors)
        a.append(x); b.append(z); y.append(c)
    return (torch.tensor(np.stack(a)).permute(0, 3, 1, 2),
            torch.tensor(np.stack(b)).permute(0, 3, 1, 2),
            torch.tensor(y, dtype=torch.long))


class ShapeField(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, a, b):
        ea = self.conv(a).flatten(1); eb = self.conv(b).flatten(1)
        return self.head(torch.cat([ea, eb], dim=1))


def main():
    tr = make_set(1200, 20261227, TRAIN_COLORS)
    te = make_set(400, 20261228, TEST_COLORS)
    shuf = te[1][torch.randperm(len(te[2]), generator=torch.Generator().manual_seed(20261229))]
    out = {"note": "raw 32x32 image shape-identity/color-invariance field; no token vocab/captions; toy; not L1/相元",
           "train_colors": "red/green/blue", "test_colors": "yellow/cyan/magenta (held-out)",
           "n_train": 1200, "n_test": 400, "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ShapeField()
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        for epoch in range(40):
            model.train()
            perm = np.random.default_rng(seed + epoch).permutation(len(tr[2]))
            for i in range(0, len(tr[2]), 64):
                idx = perm[i:i + 64]
                loss = F.cross_entropy(model(tr[0][idx], tr[1][idx]), tr[2][idx])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            full = float((model(te[0], te[1]).argmax(-1) == te[2]).float().mean())
            zero = float((model(torch.zeros_like(te[0]), torch.zeros_like(te[1])).argmax(-1) == te[2]).float().mean())
            sh = float((model(te[0], shuf).argmax(-1) == te[2]).float().mean())
        out["seeds"][str(seed)] = {
            "full": full, "zero_image": zero, "shuffled_second_image": sh,
            "params": sum(p.numel() for p in model.parameters()),
        }
    for k in ("full", "zero_image", "shuffled_second_image"):
        out["mean_" + k] = float(np.mean([out["seeds"][str(s)][k] for s in SEEDS]))
    open(os.path.join(HERE, "image_shape_rule_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
