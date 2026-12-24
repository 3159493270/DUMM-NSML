# -*- coding: utf-8 -*-
"""native_r0f_field_exam.py: after R0d-80 (field recall + text), add short segmented bit training
to push cat back > .5645; audit field recall, cat/sun, text. No comments posted."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2
import native_r0c_field_backbone as C

OUT = os.path.join(HERE, "native_r0f_field_exam_results.json")
BASE = os.path.join(HERE, "ckpt_r0d_field_replay", "seed20261221_r80.pt")
CKPT_DIR = os.path.join(HERE, "ckpt_r0f_field_exam")


def seg_eval(m, cp, sp, cb, sb, c_items, s_items):
    c_pos = [x[2] for x in c_items]; c_lens = [len(x[0]) - x[1] for x in c_items]
    s_pos = [x[2] for x in s_items]; s_lens = [len(x[0]) - x[1] for x in s_items]
    cpred = F2.gen_segments(m, cp, c_pos, c_lens)[:len(cb)]
    spred = F2.gen_segments(m, sp, s_pos, s_lens)[:len(sb)]
    return E.bits_metrics(cpred, cb), E.bits_metrics(spred, sb)


def main():
    res = {"note": "R0f: R0d-80 + segmented bit training sweep; field recall/cat/sun/text; no comments posted",
           "base_checkpoint": BASE, "runs": []}
    torch.manual_seed(20261221); random.seed(20261221)
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    items = c_items + s_items
    for n in (100, 200, 300):
        torch.manual_seed(20261221); random.seed(20261221)
        m, _ = T.load_dyn(BASE); opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses = []; m.train()
        for step in range(1, n + 1):
            m.field_ids = torch.zeros(0, dtype=torch.long)
            chunk, plen, pos = items[(step - 1) % len(items)]
            logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
            mask = torch.zeros_like(target, dtype=torch.bool); mask[plen - 1:] = True
            loss = F.cross_entropy(logits[mask][:, :2], target[mask])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if m.param_version != seen:
                opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
            losses.append(float(loss.detach()))
        m.eval()
        cat, sun = seg_eval(m, cp, sp, cb, sb, c_items, s_items)
        with torch.no_grad():
            rec_full = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
            rec_off = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        text = R2.text_ce(m, True, True)
        run = {"bit_steps": n, "cat": cat, "sun": sun, "field_full": round(rec_full, 4),
               "field_memoff": round(rec_off, 4), "text_dev_ce": text,
               "active_neurons": int(m.dyn_active.sum()), "last_loss": round(sum(losses[-50:]) / 50, 4)}
        res["runs"].append(run)
        os.makedirs(CKPT_DIR, exist_ok=True)
        torch.save({"seed": 20261221, "model": m.state_dict(), "bit_steps": n}, os.path.join(CKPT_DIR, "seed20261221_b%d.pt" % n))
        print(n, "cat", cat["bit_acc"], cat["iou"], "sun", sun["bit_acc"], "field", run["field_full"], "text", text, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
