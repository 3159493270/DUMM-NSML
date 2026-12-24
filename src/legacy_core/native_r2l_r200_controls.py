# -*- coding: utf-8 -*-
"""native_r2l_r200_controls.py: controls on best r200 checkpoint — segmented cat/sun and text
with dynamic neurons on/off and field mem on/off; no training, no comment writes."""
import json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2

OUT = os.path.join(HERE, "native_r2l_r200_controls_results.json")
CKPT = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")


def seg_eval(m, dyn_on=True):
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    saved = m.dyn_active.clone()
    if not dyn_on:
        with torch.no_grad(): m.dyn_active.zero_()
    c_pos = [x[2] for x in c_items]; c_lens = [len(x[0]) - x[1] for x in c_items]
    s_pos = [x[2] for x in s_items]; s_lens = [len(x[0]) - x[1] for x in s_items]
    cpred = F2.gen_segments(m, cp, c_pos, c_lens)[:len(cb)]
    spred = F2.gen_segments(m, sp, s_pos, s_lens)[:len(sb)]
    with torch.no_grad(): m.dyn_active = saved
    return E.bits_metrics(cpred, cb), E.bits_metrics(spred, sb)


def main():
    m, _ = T.load_dyn(CKPT); m.eval()
    res = {"note": "R2l r200 controls: segmented cat/sun + text, dyn full/dynoff, field full/memoff; no training, no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum())}
    res["seg_full"] = {"cat": seg_eval(m, True)[0], "sun": seg_eval(m, True)[1]}
    res["seg_dynoff"] = {"cat": seg_eval(m, False)[0], "sun": seg_eval(m, False)[1]}
    res["text"] = {"full": R2.text_ce(m, True, True), "memoff": R2.text_ce(m, False, True),
                   "dynoff": R2.text_ce(m, True, False), "both_off": R2.text_ce(m, False, False)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
