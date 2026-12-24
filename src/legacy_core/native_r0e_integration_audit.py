# -*- coding: utf-8 -*-
"""native_r0e_integration_audit.py: audit R0d-80 (field-recall backbone + 80 replay) across
field recall, segmented cat/sun, text CE, and multimodal readout (3 seeds). No comments posted."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2
import native_r0c_field_backbone as C
import native_r2i_label_head as I
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0e_integration_audit_results.json")
CKPT = os.path.join(HERE, "ckpt_r0d_field_replay", "seed20261221_r80.pt")


def seg_eval(m, cp, sp, cb, sb, c_items, s_items):
    c_pos = [x[2] for x in c_items]; c_lens = [len(x[0]) - x[1] for x in c_items]
    s_pos = [x[2] for x in s_items]; s_lens = [len(x[0]) - x[1] for x in s_items]
    cpred = F2.gen_segments(m, cp, c_pos, c_lens)[:len(cb)]
    spred = F2.gen_segments(m, sp, s_pos, s_lens)[:len(sb)]
    return E.bits_metrics(cpred, cb), E.bits_metrics(spred, sb)


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    cat, sun = seg_eval(m, cp, sp, cb, sb, c_items, s_items)
    with torch.no_grad():
        full_rec = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        off_rec = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
    # multimodal readout 3 seeds (same as R2k)
    data = {mod: (I.load(m, "train", mod), I.load(m, "dev", mod)) for mod in ("music", "video", "image")}
    runs = []
    for seed in (20261221, 20261222, 20261223):
        torch.manual_seed(seed); random.seed(seed); run = {"seed": seed, "head": {}}
        for mod, (tr, dv) in data.items():
            labels = sorted(set(l for _, l, _ in tr)); lid = {l: i for i, l in enumerate(labels)}
            X = torch.stack([J.hidden(m, p) for p, _, _ in tr]); Y = torch.tensor([lid[l] for _, l, _ in tr])
            head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
            for _ in range(300):
                loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
            ex = 0
            with torch.no_grad():
                for p, want, _ in dv:
                    got = labels[int(head(J.hidden(m, p)[None]).argmax(-1))]
                    if got == want: ex += 1
            run["head"][mod] = round(ex / max(1, len(dv)), 4)
        run["mean_exact"] = round(sum(run["head"].values()) / 3, 4); runs.append(run)
        print(seed, run, flush=True)
    res = {"note": "R0e audit of R0d-80 (field recall + 80 replay): field recall, segmented cat/sun, multimodal readout 3 seeds, text CE; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()),
           "field_recall": {"full": round(full_rec, 4), "memoff": round(off_rec, 4)},
           "cat": cat, "sun": sun, "text_dev_ce": R2.text_ce(m, True, True),
           "multimodal_readout_runs": runs,
           "multimodal_readout_mean": {k: round(sum(r["head"][k] for r in runs) / 3, 4) for k in ("music", "video", "image")}}
    res["multimodal_readout_mean_exact"] = round(sum(res["multimodal_readout_mean"].values()) / 3, 4)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
