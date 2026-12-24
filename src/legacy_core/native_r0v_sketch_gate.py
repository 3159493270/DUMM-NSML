# -*- coding: utf-8 -*-
"""native_r0v_sketch_gate.py: R0v — 8-class sketch image-token gate on R0j (原图 vs 镜像/rot90),
testing image-token generalization beyond sun/moon; adapter; no comments posted."""
import json, os, sys, random
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2j_label_head_3seed as J
import native_r0r_image_gate as R0r

OUT = os.path.join(HERE, "native_r0v_sketch_gate_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SK = os.path.join(N.ROOT, "教材", "sketches", "sketches.json")
SEEDS = [20261221, 20261222, 20261223]


def prompt(im):
    return [N.TAG_IMAGE] + R0r.img_tokens(im) + [N.TAG_TEXT] + list("这是什么".encode("utf-8"))


def main():
    d = json.load(open(SK, encoding="utf-8")); items = []
    for s in d.get("sketches", []):
        pix = np.asarray(s.get("pixels", []), dtype=np.float32)
        if pix.size == 0: continue
        side = int(round(pix.size ** 0.5)); arr = (pix.reshape(side, side) * 255).astype(np.uint8)
        items.append((str(s.get("label", "?")), Image.fromarray(arr).resize((32, 32)).convert("L")))
    labels = sorted(set(l for l, _ in items)); lid = {l: i for i, l in enumerate(labels)}
    views = {"orig": lambda im: im, "mirror": lambda im: ImageOps.mirror(im), "rot90": lambda im: im.rotate(90)}
    res = {"note": "R0v 8-class sketch image-token gate on R0j 3 seeds; transforms; adapter; no comments posted",
           "labels": labels, "n": len(items), "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        X = torch.stack([J.hidden(m, prompt(im)) for _, im in items]); Y = torch.tensor([lid[l] for l, _ in items])
        head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        for _ in range(500):
            loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
        run = {"seed": seed, "views": {}}
        for vn, fn in views.items():
            ex = 0
            with torch.no_grad():
                for l, im in items:
                    h = J.hidden(m, prompt(fn(im)))
                    if labels[int(head(h[None]).argmax(-1))] == l: ex += 1
            run["views"][vn] = round(ex / max(1, len(items)), 4)
        res["runs"].append(run); print(seed, run, flush=True)
    res["mean"] = {vn: round(sum(r["views"][vn] for r in res["runs"]) / 3, 4) for vn in views}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"labels": labels, "mean": res["mean"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
