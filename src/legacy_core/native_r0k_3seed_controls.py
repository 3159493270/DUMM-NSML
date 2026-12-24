# -*- coding: utf-8 -*-
"""native_r0k_3seed_controls.py: controls on the 3 R0j integrated checkpoints — field recall
full/memoff, segmented cat/sun full/dynoff, text 4 modes; no training, no comment writes."""
import json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2
import native_r0c_field_backbone as C
import native_r0e_integration_audit as A

OUT = os.path.join(HERE, "native_r0k_3seed_controls_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def seg_eval(m, dyn_on=True):
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    saved = m.dyn_active.clone()
    if not dyn_on:
        with torch.no_grad(): m.dyn_active.zero_()
    cat, sun = A.seg_eval(m, cp, sp, cb, sb, c_items, s_items)
    with torch.no_grad(): m.dyn_active = saved
    return cat, sun


def main():
    res = {"note": "R0k controls on 3 R0j checkpoints; no training, no comments posted", "runs": []}
    for seed in SEEDS:
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        run = {"seed": seed}
        with torch.no_grad():
            run["field_full"] = round(sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS), 4)
            run["field_memoff"] = round(sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS), 4)
        run["seg_full"] = dict(zip(("cat", "sun"), seg_eval(m, True)))
        run["seg_dynoff"] = dict(zip(("cat", "sun"), seg_eval(m, False)))
        run["text"] = {"full": R2.text_ce(m, True, True), "memoff": R2.text_ce(m, False, True),
                       "dynoff": R2.text_ce(m, True, False), "both_off": R2.text_ce(m, False, False)}
        run["active_neurons"] = int(m.dyn_active.sum())
        res["runs"].append(run)
        print(seed, "field", run["field_full"], run["field_memoff"],
              "cat full/dynoff", run["seg_full"]["cat"]["bit_acc"], run["seg_dynoff"]["cat"]["bit_acc"],
              "text", run["text"], flush=True)
    def avg(f):
        v = [f(r) for r in res["runs"]]; return round(sum(v) / len(v), 4)
    res["means"] = {
        "field_full": avg(lambda r: r["field_full"]), "field_memoff": avg(lambda r: r["field_memoff"]),
        "cat_full": avg(lambda r: r["seg_full"]["cat"]["bit_acc"]), "cat_dynoff": avg(lambda r: r["seg_dynoff"]["cat"]["bit_acc"]),
        "sun_full": avg(lambda r: r["seg_full"]["sun"]["bit_acc"]), "sun_dynoff": avg(lambda r: r["seg_dynoff"]["sun"]["bit_acc"]),
        "text_full": avg(lambda r: r["text"]["full"]), "text_memoff": avg(lambda r: r["text"]["memoff"]),
        "text_dynoff": avg(lambda r: r["text"]["dynoff"]), "text_both_off": avg(lambda r: r["text"]["both_off"]),
        "active": avg(lambda r: r["active_neurons"])}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["means"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
