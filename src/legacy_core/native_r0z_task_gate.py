# -*- coding: utf-8 -*-
"""native_r0z_task_gate.py: R0z — verify task-gated field use on R0j 3 seeds: field ON for
field recall/segmented bits, field OFF (memoff) for text; multi dynoff readout separate.
No training, no comment writes."""
import json, os, sys, random
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2
import native_r0c_field_backbone as C
import native_r0e_integration_audit as A

OUT = os.path.join(HERE, "native_r0z_task_gate_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def main():
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    res = {"note": "R0z task-gated field: field ON for field recall/segmented bits, memoff for text; R0j 3 seeds; no comments posted", "runs": []}
    for seed in SEEDS:
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        with torch.no_grad():
            ff = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
            fo = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        cat, sun = A.seg_eval(m, cp, sp, cb, sb, c_items, s_items)
        run = {"seed": seed, "field_full": round(ff, 4), "field_memoff": round(fo, 4),
               "cat": cat["bit_acc"], "cat_iou": cat["iou"], "sun": sun["bit_acc"], "sun_iou": sun["iou"],
               "text_memoff": R2.text_ce(m, False, True), "text_full": R2.text_ce(m, True, True),
               "active": int(m.dyn_active.sum())}
        res["runs"].append(run); print(seed, run, flush=True)
    for k in ("field_full", "field_memoff", "cat", "cat_iou", "sun", "sun_iou", "text_memoff", "text_full"):
        vals = [r[k] for r in res["runs"]]; res.setdefault("summary", {})[k] = round(sum(vals) / len(vals), 4)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
