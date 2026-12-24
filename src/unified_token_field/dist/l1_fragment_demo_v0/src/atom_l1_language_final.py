# -*- coding: utf-8 -*-
"""L1 partial: raw Chinese grapheme glyph -> pinyin final atom;
font-holdout; standalone CNN; partial L1 only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEEDS = [20262851, 20262852, 20262853]
FONTS_TRAIN = ["msyh.ttc", "simsun.ttc", "simhei.ttf"]
FONTS_HOLD = ["deng.ttf", "simkai.ttf"]
FONT_DIR = r"C:\Windows\Fonts"
PER_FONT_CLASS = 30


def render(path, ch, rng):
    img = Image.new("L", (32, 32), 255)
    d = ImageDraw.Draw(img)
    size = int(rng.integers(20, 29))
    font = ImageFont.truetype(os.path.join(FONT_DIR, path), size)
    box = d.textbbox((0, 0), ch, font=font)
    w = box[2] - box[0]; h = box[3] - box[1]
    x = (32 - w) / 2 - box[0] + int(rng.integers(-1, 2))
    y = (32 - h) / 2 - box[1] + int(rng.integers(-1, 2))
    d.text((x, y), ch, font=font, fill=0)
    return np.asarray(img, dtype=np.float32) / 255.0


def make_split(fonts, chars, labels, rng):
    xs, ys = [], []
    for f in fonts:
        for ci, ch in enumerate(chars):
            for _ in range(PER_FONT_CLASS):
                xs.append(render(f, ch, rng)); ys.append(labels[ci])
    return torch.tensor(np.stack(xs)[:, None, :, :]), torch.tensor(ys)


class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.GELU(), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.net(x)


def main():
    torch.set_num_threads(4); t0 = time.time()
    from field_v14_train import load_pairs
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "相元_原子表_v2", "language_feed_v0"))
    from build_phonology import parse_syllable
    pairs, initials, missing, n_init = load_pairs()
    chars = [p["char"] for p in pairs]
    finals = []
    for p in pairs:
        parsed = parse_syllable(p.get("pinyin", ""))
        if parsed is None:
            raise RuntimeError("cannot parse pinyin for %r" % p.get("char"))
        finals.append(parsed[1])
    fclasses = sorted(set(finals)); idx = {v: i for i, v in enumerate(fclasses)}
    labels = [idx[f] for f in finals]
    rng = np.random.default_rng(20262850)
    Xtr, ytr = make_split(FONTS_TRAIN, chars, labels, rng)
    Xho, yho = make_split(FONTS_HOLD, chars, labels, rng)
    res = {"prereg": "atom_l1_language_final_preregistration.md", "seeds": SEEDS,
           "n_graphemes": len(chars), "n_final_classes": len(fclasses),
           "finals": fclasses, "train_fonts": FONTS_TRAIN, "holdout_fonts": FONTS_HOLD,
           "n_train": len(Xtr), "n_holdout": len(Xho),
           "criterion": "holdout acc mean >= .85 and every seed >= .80; no NaN",
           "scope": "L1 partial only: grapheme glyph image -> pinyin final atom; no initial/tone/grammar/meaning, no atom->image, not unified field",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = SmallCNN(len(fclasses)); opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for ep in range(100):
            model.train(); order = torch.randperm(len(Xtr))
            for i in range(0, len(order), 64):
                ii = order[i:i + 64]
                loss = F.cross_entropy(model(Xtr[ii]), ytr[ii])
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
    res["passed"] = bool(res["mean_holdout"] >= .85 and min(r["holdout_acc"] for r in res["runs"]) >= .80)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 partial raw grapheme glyph -> pinyin final; font-holdout; standalone CNN; "
                   "not full L1/not language understanding/not unified field; no release.")
    open(os.path.join(HERE, "atom_l1_language_final_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
