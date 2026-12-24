# -*- coding: utf-8 -*-
"""native_r4_d512_3seed.py: R4 next clean scale step — D512 ScaledFieldDyn from scratch,
same R0j recipe as D128/D256 3-seed comparison; 3 seeds; no comments posted."""
import json, os, sys, random
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_r2f_segment_pos as F2
import native_r4_scaled as R4
import native_r4_clean_scale as R4C

OUT = os.path.join(HERE, "native_r4_d512_3seed_results.json")
SEEDS = [20261221, 20261222, 20261223]
R4.D = 512


def main():
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220); items = c_items + s_items
    text = torch.tensor(R4C.text_stream(), dtype=torch.long)
    res = {"note": "R4 D512 clean from-scratch 3 seeds, same R0j recipe; no comments posted", "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed); R4C.SEED = seed
        m = R4.ScaledFieldDyn()
        r = R4C.run(m, "D512_s%d" % seed, cp, sp, cb, sb, c_items, s_items, items, text)
        r["seed"] = seed
        res["runs"].append(r)
        print(seed, r["params"], r["field_full"], r["cat"]["bit_acc"], r["sun"]["bit_acc"], r["text_dev_ce"], flush=True)
    def stat(key):
        v = []
        for r in res["runs"]:
            x = r
            for k in key.split("."): x = x[k]
            v.append(x)
        mu = sum(v) / len(v)
        return {"mean": round(mu, 4), "std": round((sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5, 4)}
    res["summary"] = {k: stat(k) for k in ("field_full", "cat.bit_acc", "cat.iou", "sun.bit_acc", "sun.iou", "text_dev_ce", "active_neurons", "params")}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
