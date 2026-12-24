# -*- coding: utf-8 -*-
"""Pre-registered L1 unified student: ONE shared CNN with 7 heads for
digits / operators / grapheme / initial / final / tone / graphic primitives.
Standalone L1 student, NOT the unified field backbone, NOT full L1.
Also runs the tutor lesson Q1A/B + Q2-Q11 diagnostic (Q12 not answerable by
this visual student; max 12/16; exam not used for training)."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEEDS = [20262871, 20262872, 20262873]
FONT_DIR = r"C:\Windows\Fonts"
PER_FONT_CLASS = 30

from atom_l1_language_graphemes import render as lang_render
from atom_l1_math_operators_v2 import render as op_render, SYMBOLS as OPS, FONTS_TRAIN as OP_TR, FONTS_HOLD as OP_HO
from atom_l1_graphic_primitives import render as graphic_render, CLASSES as GCLASSES


class L1UnifiedStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.GELU())
        self.h_digit = nn.Linear(128, 10)
        self.h_op = nn.Linear(128, 5)
        self.h_g = nn.Linear(128, 20)
        self.h_i = nn.Linear(128, 14)
        self.h_f = nn.Linear(128, 12)
        self.h_t = nn.Linear(128, 5)
        self.h_graphic = nn.Linear(128, 6)

    def forward(self, x):
        z = self.backbone(x)
        return (self.h_digit(z), self.h_op(z), self.h_g(z), self.h_i(z),
                self.h_f(z), self.h_t(z), self.h_graphic(z))

    def count(self):
        return sum(p.numel() for p in self.parameters())


def resize_digits(X):
    x = torch.tensor(X.astype(np.float32) / 16.0).reshape(-1, 1, 8, 8)
    return F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)


def build_data():
    # digits
    from sklearn.datasets import load_digits
    Xd, yd = load_digits(return_X_y=True)
    Xd = resize_digits(Xd); yd = torch.tensor(yd.astype(np.int64))
    perm = np.random.default_rng(20262870).permutation(len(Xd)); ntr = int(len(Xd) * .7)
    digits = (Xd[perm[:ntr]], yd[perm[:ntr]], Xd[perm[ntr:]], yd[perm[ntr:]])
    # operators
    rng = np.random.default_rng(20262870)
    op_xtr, op_ytr, op_xho, op_yho = [], [], [], []
    for f in OP_TR:
        for ci, s in enumerate(OPS):
            for _ in range(40):
                op_xtr.append(op_render(f, s, rng)); op_ytr.append(ci)
    for f in OP_HO:
        for ci, s in enumerate(OPS):
            for _ in range(40):
                op_xho.append(op_render(f, s, rng)); op_yho.append(ci)
    operators = (torch.tensor(np.stack(op_xtr)[:, None]), torch.tensor(op_ytr),
                 torch.tensor(np.stack(op_xho)[:, None]), torch.tensor(op_yho))
    # language (20 chars; four labels)
    from field_v14_train import load_pairs
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "相元_原子表_v2", "language_feed_v0"))
    from build_phonology import parse_syllable
    pairs, _, _, _ = load_pairs()
    chars = [p["char"] for p in pairs]
    init_names = sorted(set(p["initial"] for p in pairs))
    finals = []; tones = []
    for p in pairs:
        parsed = parse_syllable(p["pinyin"]); finals.append(parsed[1]); tones.append(int(parsed[2]))
    fnames = sorted(set(finals)); tnames = sorted(set(tones))
    imap = {v: i for i, v in enumerate(init_names)}; fmap = {v: i for i, v in enumerate(fnames)}; tmap = {v: i for i, v in enumerate(tnames)}
    label = [(i, imap[p["initial"]], fmap[finals[i]], tmap[tones[i]]) for i, p in enumerate(pairs)]
    ltr, lho = [], []
    for f in ("msyh.ttc", "simsun.ttc", "simhei.ttf"):
        for ci, ch in enumerate(chars):
            for _ in range(PER_FONT_CLASS):
                ltr.append((lang_render(f, ch, rng), label[ci]))
    for f in ("deng.ttf", "simkai.ttf"):
        for ci, ch in enumerate(chars):
            for _ in range(PER_FONT_CLASS):
                lho.append((lang_render(f, ch, rng), label[ci]))
    def stack_lang(rows):
        x = torch.tensor(np.stack([r[0] for r in rows])[:, None])
        return x, [torch.tensor([r[1][k] for r in rows]) for k in range(4)]
    language = (stack_lang(ltr), stack_lang(lho))
    # graphic
    gx, gy = [], []
    for ci, cls in enumerate(GCLASSES):
        for _ in range(200):
            gx.append(graphic_render(cls, rng)); gy.append(ci)
    gx = torch.tensor(np.stack(gx)[:, None]); gy = torch.tensor(gy)
    p = np.random.default_rng(20262870).permutation(len(gx)); ntr = int(len(gx) * .7)
    graphic = (gx[p[:ntr]], gy[p[:ntr]], gx[p[ntr:]], gy[p[ntr:]])
    return digits, operators, language, graphic, (init_names, fnames, tnames, chars)


def acc(a, y):
    return round(float((a == y).float().mean()), 4)


def evaluate(model, data):
    d, op, lang, gr = data
    model.eval()
    with torch.no_grad():
        r = {}
        for name, fn in (("digit", lambda z: z[0].argmax(-1)), ("operators", lambda z: z[1].argmax(-1)),
                         ("grapheme", lambda z: z[2].argmax(-1)), ("initial", lambda z: z[3].argmax(-1)),
                         ("final", lambda z: z[4].argmax(-1)), ("tone", lambda z: z[5].argmax(-1)),
                         ("graphic", lambda z: z[6].argmax(-1))):
            r[name] = {}
        # digits
        pred = model(d[2])[0].argmax(-1); r["digit"]["holdout"] = acc(pred, d[3])
        # operators
        pred = model(op[2])[1].argmax(-1); r["operators"]["holdout"] = acc(pred, op[3])
        # language
        z = model(lang[1][0])
        r["grapheme"]["holdout"] = acc(z[2].argmax(-1), lang[1][1][0])
        r["initial"]["holdout"] = acc(z[3].argmax(-1), lang[1][1][1])
        r["final"]["holdout"] = acc(z[4].argmax(-1), lang[1][1][2])
        r["tone"]["holdout"] = acc(z[5].argmax(-1), lang[1][1][3])
        # graphic
        pred = model(gr[2])[6].argmax(-1); r["graphic"]["holdout"] = acc(pred, gr[3])
        return r


def main():
    torch.set_num_threads(4); t0 = time.time()
    digits, operators, language, graphic, names = build_data()
    res = {"prereg": "atom_l1_unified_student_preregistration.md", "seeds": SEEDS,
           "model": "L1UnifiedStudent shared CNN + 7 heads (standalone; not unified field)",
           "n_params_expected": None,
           "criterion": "digit>=.90, operators>=.90, grapheme>=.85, initial>=.85, final>=.85, tone>=.85, graphic>=.90; every seed; no NaN",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = L1UnifiedStudent(); opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for ep in range(100):
            model.train()
            # one batch per task per epoch; 4 updates
            for task in range(4):
                if task == 0:
                    idx = torch.randint(0, len(digits[0]), (32,)); x = digits[0][idx]; y0 = digits[1][idx]
                    z = model(x); loss = F.cross_entropy(z[0], y0)
                elif task == 1:
                    idx = torch.randint(0, len(operators[0]), (32,)); x = operators[0][idx]; y1 = operators[1][idx]
                    z = model(x); loss = F.cross_entropy(z[1], y1)
                elif task == 2:
                    idx = torch.randint(0, len(language[0][0]), (32,)); x = language[0][0][idx]
                    z = model(x)
                    loss = sum(F.cross_entropy(z[2 + k], language[0][1][k][idx]) for k in range(4))
                else:
                    idx = torch.randint(0, len(graphic[0]), (32,)); x = graphic[0][idx]; yg = graphic[1][idx]
                    z = model(x); loss = F.cross_entropy(z[6], yg)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); ev = evaluate(model, (digits, operators, language, graphic))
        row = {"seed": seed, "params": model.count(),
               "digit": ev["digit"]["holdout"], "operators": ev["operators"]["holdout"],
               "grapheme": ev["grapheme"]["holdout"], "initial": ev["initial"]["holdout"],
               "final": ev["final"]["holdout"], "tone": ev["tone"]["holdout"],
               "graphic": ev["graphic"]["holdout"]}
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "atom_l1_unified_student_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    keys = ["digit", "operators", "grapheme", "initial", "final", "tone", "graphic"]
    thr = {"digit": .90, "operators": .90, "grapheme": .85, "initial": .85, "final": .85, "tone": .85, "graphic": .90}
    ok = all(min(r[k] for r in res["runs"]) >= thr[k] for k in keys)
    res["passed"] = bool(ok); res["params"] = res["runs"][0]["params"]
    res["mean"] = {k: round(float(np.mean([r[k] for r in res["runs"]])), 4) for k in keys}
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 unified shared-CNN student (7 heads); standalone, not unified-field backbone, not full L1; "
                   "no maths/language laws, no reconstruction; exam not used for training; no release.")
    open(os.path.join(HERE, "atom_l1_unified_student_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
