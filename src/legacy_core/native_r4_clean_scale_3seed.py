# -*- coding: utf-8 -*-
"""native_r4_clean_scale_3seed.py: 3-seed clean scale comparison D128 vs D256 from scratch
on same R0j recipe; no comment writes."""
import json, os, sys, random
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_unified_dyn as D128
import native_r2f_segment_pos as F2
import native_r4_scaled as R4
import native_r4_clean_scale as R4C

OUT = os.path.join(HERE, "native_r4_clean_scale_3seed_results.json")
SEEDS = [20261221, 20261222, 20261223]


def main():
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220); items = c_items + s_items
    text = torch.tensor(R4C.text_stream(), dtype=torch.long)
    res = {"note": "R4 clean scale 3 seeds D128 vs D256 from scratch, same R0j recipe; no comments posted", "runs": []}
    for seed in SEEDS:
        row = {"seed": seed}
        for tag, cls in (("D128", D128.NativeFieldDyn), ("D256", R4.ScaledFieldDyn)):
            torch.manual_seed(seed); random.seed(seed); R4C.SEED = seed
            m = cls()
            r = R4C.run(m, "%s_s%d" % (tag, seed), cp, sp, cb, sb, c_items, s_items, items, text)
            row[tag] = r
        res["runs"].append(row)
        print(seed, "D128", row["D128"]["field_full"], row["D128"]["cat"]["bit_acc"], row["D128"]["sun"]["bit_acc"], row["D128"]["text_dev_ce"],
              "| D256", row["D256"]["field_full"], row["D256"]["cat"]["bit_acc"], row["D256"]["sun"]["bit_acc"], row["D256"]["text_dev_ce"], flush=True)
    def stat(tag, get):
        v = [get(r[tag]) for r in res["runs"]]; mu = sum(v) / len(v)
        return {"mean": round(mu, 4), "std": round((sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5, 4)}
    res["summary"] = {}
    for tag in ("D128", "D256"):
        res["summary"][tag] = {
            "field_full": stat(tag, lambda x: x["field_full"]),
            "cat_acc": stat(tag, lambda x: x["cat"]["bit_acc"]),
            "cat_iou": stat(tag, lambda x: x["cat"]["iou"]),
            "sun_acc": stat(tag, lambda x: x["sun"]["bit_acc"]),
            "sun_iou": stat(tag, lambda x: x["sun"]["iou"]),
            "text_ce": stat(tag, lambda x: x["text_dev_ce"]),
            "active": stat(tag, lambda x: x["active_neurons"]),
            "params": stat(tag, lambda x: x["params"])}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
