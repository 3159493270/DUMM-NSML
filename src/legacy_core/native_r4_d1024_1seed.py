# -*- coding: utf-8 -*-
"""native_r4_d1024_1seed.py: R4 L1-ish step — D1024 ScaledFieldDyn (approx 6.8M params)
from scratch, same R0j recipe; 1 seed; no comments posted."""
import json, os, sys, random
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_r2f_segment_pos as F2
import native_r4_scaled as R4
import native_r4_clean_scale as R4C

OUT = os.path.join(HERE, "native_r4_d1024_1seed_results.json")
SEED = 20261221
R4.D = 1024


def main():
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220); items = c_items + s_items
    text = torch.tensor(R4C.text_stream(), dtype=torch.long)
    torch.manual_seed(SEED); random.seed(SEED); R4C.SEED = SEED
    m = R4.ScaledFieldDyn()
    r = R4C.run(m, "D1024_s%d" % SEED, cp, sp, cb, sb, c_items, s_items, items, text)
    r["seed"] = SEED
    res = {"note": "R4 D1024 L1-ish from scratch, same R0j recipe; 1 seed; no comments posted", "run": r}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
