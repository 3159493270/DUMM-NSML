# -*- coding: utf-8 -*-
"""native_r0q_sun_moon_gate.py: R0q — two-class sun/moon bit readout + linear gate on R0j
3 seeds, using a synthetic moon bitmap as negative; checks sun/moon discrimination vs the
single-class failure in R0p. Adapter, prompt-word gate, not visual understanding; no comments."""
import json, os, sys, random
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0q_sun_moon_gate_results.json")
MOON = os.path.join(HERE, "moon_emoji.png")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def make_moon():
    im = Image.new("L", (32, 32), 255)
    d = ImageDraw.Draw(im)
    d.ellipse((2, 2, 30, 30), fill=0)
    d.ellipse((10, 0, 34, 24), fill=255)
    im.save(MOON)
    a = np.asarray(im.convert("L"), dtype=np.float32)
    return (a < 150).astype(np.int64).reshape(-1)


def p(s): return [N.TAG_TEXT] + list(s.encode("utf-8"))


def main():
    moon_bits = make_moon(); sun_bits = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    sb = torch.tensor(sun_bits, dtype=torch.float32); mb = torch.tensor(moon_bits, dtype=torch.float32)
    res = {"note": "R0q sun/moon two-class bit readout + gate on R0j 3 seeds; moon=synthetic; prompt-word gate, not visual understanding; no comments posted",
           "moon_ones": int(moon_bits.sum()), "sun_ones": int(sun_bits.sum()), "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        hsun = J.hidden(m, p("这是太阳")); hmoon = J.hidden(m, p("这是月亮"))
        sh = nn.Linear(N.D, 1024); mh = nn.Linear(N.D, 1024)
        os_ = torch.optim.Adam(sh.parameters(), lr=1e-2); om = torch.optim.Adam(mh.parameters(), lr=1e-2)
        for _ in range(800):
            ls = F.binary_cross_entropy_with_logits(sh(hsun[None]), sb[None]); os_.zero_grad(); ls.backward(); os_.step()
            lm = F.binary_cross_entropy_with_logits(mh(hmoon[None]), mb[None]); om.zero_grad(); lm.backward(); om.step()
        # gate on base prompt hidden (sun=0, moon=1)
        Xg = torch.stack([hsun, hmoon]); Yg = torch.tensor([0, 1])
        gate = nn.Linear(N.D, 2); og = torch.optim.Adam(gate.parameters(), lr=1e-2)
        for _ in range(500):
            lg = F.cross_entropy(gate(Xg), Yg); og.zero_grad(); lg.backward(); og.step()
        def ev(prompt, target):
            with torch.no_grad():
                h = J.hidden(m, p(prompt)); g = int(gate(h[None]).argmax()); head = sh if g == 0 else mh
                pr = (head(h[None]) > 0).int()[0]; t = target.int()
                return {"gate": "sun" if g == 0 else "moon", "bit_acc": round(float((pr == t).float().mean()), 4),
                        "exact": bool(pr.eq(t).all())}
        run = {"seed": seed,
               "sun_base": ev("这是太阳", sb), "sun_para": ev("太阳", sb),
               "moon_base": ev("这是月亮", mb), "moon_para": ev("月亮", mb)}
        res["runs"].append(run)
        print(seed, run, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"moon_ones": int(moon_bits.sum()), "sun_ones": int(sun_bits.sum()),
        "mean_by_prompt": {k: round(sum(r[k]["bit_acc"] for r in res["runs"]) / 3, 4) for k in ("sun_base", "sun_para", "moon_base", "moon_para")}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
