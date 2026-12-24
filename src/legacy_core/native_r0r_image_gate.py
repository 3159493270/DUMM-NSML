# -*- coding: utf-8 -*-
"""native_r0r_image_gate.py: R0r — give actual image tokens (not just prompt words) to R0j:
sun/moon 32x32 → 16 image tokens + [TAG_TEXT]这是什么; train gate/bit readouts on originals,
test originals and image transforms (mirror/rotate). Adapter; no comments posted."""
import json, os, sys, random
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0r_image_gate_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def img_tokens(im):
    a = np.asarray(im.convert("L").resize((24, 24)), dtype=np.float32) / 255.0
    p = a.reshape(4, 6, 4, 6); toks = []
    for r in range(4):
        for c in range(4):
            q = p[r, :, c, :]; rs = float(np.std(q.mean(1))); cs = float(np.std(q.mean(0)))
            o = 3 if (rs > .05 and cs > .05) else 1 if (rs > cs and rs > .05) else 2 if (cs > rs and cs > .05) else 0
            toks.append(int(np.clip(round(float(q.mean()) * 15), 0, 15)) * 4 + o)
    return toks


def prompt_for(im):
    return [N.TAG_IMAGE] + img_tokens(im) + [N.TAG_TEXT] + list("这是什么".encode("utf-8"))


def main():
    sun_im = Image.open(os.path.join(HERE, "sun_emoji.png")).convert("L").resize((32, 32))
    moon_im = Image.open(os.path.join(HERE, "moon_emoji.png")).convert("L").resize((32, 32))
    views = {"orig": lambda im: im, "mirror": lambda im: ImageOps.mirror(im), "rot90": lambda im: im.rotate(90)}
    sun_bits = torch.tensor(E.img_bits(os.path.join(HERE, "sun_emoji.png")), dtype=torch.float32)
    moon_bits = torch.tensor(E.img_bits(os.path.join(HERE, "moon_emoji.png")), dtype=torch.float32)
    res = {"note": "R0r image-token sun/moon gate + bit readout on R0j 3 seeds; transforms held out; adapter; no comments posted", "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        h_sun = J.hidden(m, prompt_for(sun_im)); h_moon = J.hidden(m, prompt_for(moon_im))
        # gate train on two original images
        gate = nn.Linear(N.D, 2); og = torch.optim.Adam(gate.parameters(), lr=1e-2)
        Xg = torch.stack([h_sun, h_moon]); Yg = torch.tensor([0, 1])
        for _ in range(500):
            lg = F.cross_entropy(gate(Xg), Yg); og.zero_grad(); lg.backward(); og.step()
        # bit heads train on two originals
        sh = nn.Linear(N.D, 1024); mh = nn.Linear(N.D, 1024)
        os_ = torch.optim.Adam(sh.parameters(), lr=1e-2); om = torch.optim.Adam(mh.parameters(), lr=1e-2)
        for _ in range(800):
            ls = F.binary_cross_entropy_with_logits(sh(h_sun[None]), sun_bits[None]); os_.zero_grad(); ls.backward(); os_.step()
            lm = F.binary_cross_entropy_with_logits(mh(h_moon[None]), moon_bits[None]); om.zero_grad(); lm.backward(); om.step()
        run = {"seed": seed, "views": {}}
        for vn, fn in views.items():
            out = {}
            for nm, im, bits, head in (("sun", sun_im, sun_bits, sh), ("moon", moon_im, moon_bits, mh)):
                h = J.hidden(m, prompt_for(fn(im)))
                with torch.no_grad():
                    g = int(gate(h[None]).argmax()); pr = (head(h[None]) > 0).int()[0]; t = bits.int()
                    out[nm] = {"gate": "sun" if g == 0 else "moon", "bit_acc": round(float((pr == t).float().mean()), 4),
                               "exact": bool(pr.eq(t).all())}
            run["views"][vn] = out
        res["runs"].append(run)
        print(seed, {vn: (run["views"][vn]["sun"]["gate"], run["views"][vn]["moon"]["gate"],
                           run["views"][vn]["sun"]["bit_acc"], run["views"][vn]["moon"]["bit_acc"]) for vn in views}, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
