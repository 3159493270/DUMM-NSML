# -*- coding: utf-8 -*-
"""native_r0s_field_image_memory.py: R0s — write 16 image tokens of sun/moon into field_ids,
query 这是什么, full vs memoff; 3 seeds + mirrors/rot90. Adapter; no comments posted."""
import json, os, sys, random
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r0r_image_gate as R0r

OUT = os.path.join(HERE, "native_r0s_field_image_memory_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def hfield(m, mem_ids, query):
    with torch.no_grad():
        m.field_ids = torch.tensor(mem_ids, dtype=torch.long)
        ctx = torch.cat([m._ctx(True), torch.tensor(query, dtype=torch.long)], 0)
        h, _ = m.gru(m.embed(ctx)[None]); h = h[0]
        act = F.relu(h @ m.dyn_in.t()) * m.dyn_active.float()
        return (h + act @ m.dyn_out.t())[-1].detach()


def main():
    sun_im = Image.open(os.path.join(HERE, "sun_emoji.png")).convert("L").resize((32, 32))
    moon_im = Image.open(os.path.join(HERE, "moon_emoji.png")).convert("L").resize((32, 32))
    views = {"orig": lambda im: im, "mirror": lambda im: ImageOps.mirror(im), "rot90": lambda im: im.rotate(90)}
    query = [N.TAG_TEXT] + list("这是什么".encode("utf-8"))
    res = {"note": "R0s image tokens written into field_ids; gate full vs memoff on transforms; R0j 3 seeds; adapter; no comments posted", "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        mem_sun = [N.TAG_IMAGE] + R0r.img_tokens(sun_im)
        mem_moon = [N.TAG_IMAGE] + R0r.img_tokens(moon_im)
        hs = hfield(m, mem_sun, query); hm = hfield(m, mem_moon, query)
        gate = nn.Linear(N.D, 2); opt = torch.optim.Adam(gate.parameters(), lr=1e-2)
        X = torch.stack([hs, hm]); Y = torch.tensor([0, 1])
        for _ in range(500):
            loss = F.cross_entropy(gate(X), Y); opt.zero_grad(); loss.backward(); opt.step()
        run = {"seed": seed, "views": {}}
        for vn, fn in views.items():
            o = {}
            for nm, im, cls in (("sun", sun_im, 0), ("moon", moon_im, 1)):
                mem = [N.TAG_IMAGE] + R0r.img_tokens(fn(im))
                hf = hfield(m, mem, query); ho = hfield(m, [], query)
                with torch.no_grad():
                    pf = int(gate(hf[None]).argmax()); po = int(gate(ho[None]).argmax())
                o[nm] = {"full_gate": "sun" if pf == 0 else "moon", "full_ok": pf == cls,
                         "memoff_gate": "sun" if po == 0 else "moon", "memoff_ok": po == cls}
            run["views"][vn] = o
        res["runs"].append(run)
        print(seed, {vn: (run["views"][vn]["sun"]["full_ok"], run["views"][vn]["moon"]["full_ok"],
                           run["views"][vn]["sun"]["memoff_ok"], run["views"][vn]["moon"]["memoff_ok"]) for vn in views}, flush=True)
    # aggregate rates
    agg = {}
    for vn in views:
        for nm in ("sun", "moon"):
            for k in ("full_ok", "memoff_ok"):
                key = vn + "_" + nm + "_" + k; agg[key] = round(sum(r["views"][vn][nm][k] for r in res["runs"]) / 3, 2)
    res["aggregate_accuracy"] = agg
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"aggregate": agg}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
