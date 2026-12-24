# -*- coding: utf-8 -*-
"""native_final_candidate_eval.py: one-shot 3-seed candidate audit on R0j:
field recall (full/memoff), segmented cat/sun, multimodal dynoff linear readout,
text full/memoff, active count. No training of backbone; no comment writes."""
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
import native_r0e_integration_audit as A
import native_r2i_label_head as I
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_final_candidate_eval_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def multi_dynoff(m, seed):
    torch.manual_seed(seed); random.seed(seed); out = {}
    for mod in ("music", "video", "image"):
        tr = I.load(m, "train", mod); dv = I.load(m, "dev", mod)
        labels = sorted(set(l for _, l, _ in tr)); lid = {l: i for i, l in enumerate(labels)}
        X = torch.stack([J.hidden(m, p, False) for p, _, _ in tr]); Y = torch.tensor([lid[l] for _, l, _ in tr])
        head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        for _ in range(300):
            loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
        ex = 0
        with torch.no_grad():
            for p, want, _ in dv:
                if labels[int(head(J.hidden(m, p, False)[None]).argmax(-1))] == want: ex += 1
        out[mod] = round(ex / max(1, len(dv)), 4)
    out["mean"] = round(sum(out[k] for k in ("music", "video", "image")) / 3, 4)
    return out


def main():
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    res = {"note": "Final candidate audit R0j 3 seeds: field recall, segmented cat/sun, multi dynoff readout, text full/memoff; no comments posted", "runs": []}
    for seed in SEEDS:
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        with torch.no_grad():
            ff = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
            fo = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        cat, sun = A.seg_eval(m, cp, sp, cb, sb, c_items, s_items)
        run = {"seed": seed, "field_full": round(ff, 4), "field_memoff": round(fo, 4),
               "cat": cat, "sun": sun, "text_full": R2.text_ce(m, True, True),
               "text_memoff": R2.text_ce(m, False, True), "multi_dynoff": multi_dynoff(m, seed),
               "active": int(m.dyn_active.sum()), "params": sum(p.numel() for p in m.parameters())}
        res["runs"].append(run); print(seed, "field", run["field_full"], "cat", cat["bit_acc"], "sun", sun["bit_acc"], "multi", run["multi_dynoff"]["mean"], "text off", run["text_memoff"], flush=True)
    def st(get):
        v = [get(r) for r in res["runs"]]; mu = sum(v) / len(v)
        return {"mean": round(mu, 4), "std": round((sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5, 4)}
    res["summary"] = {
        "field_full": st(lambda r: r["field_full"]), "field_memoff": st(lambda r: r["field_memoff"]),
        "cat_acc": st(lambda r: r["cat"]["bit_acc"]), "cat_iou": st(lambda r: r["cat"]["iou"]),
        "sun_acc": st(lambda r: r["sun"]["bit_acc"]), "sun_iou": st(lambda r: r["sun"]["iou"]),
        "text_full": st(lambda r: r["text_full"]), "text_memoff": st(lambda r: r["text_memoff"]),
        "multi_dynoff_mean": st(lambda r: r["multi_dynoff"]["mean"]),
        "active": st(lambda r: r["active"]), "params": st(lambda r: r["params"])}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
