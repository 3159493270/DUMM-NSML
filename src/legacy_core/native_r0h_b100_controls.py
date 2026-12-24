# -*- coding: utf-8 -*-
"""native_r0h_b100_controls.py: controls on b100 — field recall full/memoff, segmented cat/sun
dyn full/dynoff, text 4 modes; no training, no comments posted."""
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

OUT = os.path.join(HERE, "native_r0h_b100_controls_results.json")
CKPT = os.path.join(HERE, "ckpt_r0f_field_exam", "seed20261221_b100.pt")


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
    m, _ = T.load_dyn(CKPT); m.eval()
    res = {"note": "R0h b100 controls: field recall full/memoff; segmented cat/sun full/dynoff; text 4 modes; no training, no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum())}
    with torch.no_grad():
        res["field_recall"] = {
            "full": round(sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS), 4),
            "memoff": round(sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS), 4)}
    res["seg_full"] = dict(zip(("cat", "sun"), seg_eval(m, True)))
    res["seg_dynoff"] = dict(zip(("cat", "sun"), seg_eval(m, False)))
    res["text"] = {"full": R2.text_ce(m, True, True), "memoff": R2.text_ce(m, False, True),
                   "dynoff": R2.text_ce(m, True, False), "both_off": R2.text_ce(m, False, False)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
