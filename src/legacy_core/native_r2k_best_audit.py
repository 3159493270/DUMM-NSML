# -*- coding: utf-8 -*-
"""native_r2k_best_audit.py: audit the current best r200 checkpoint across all three exams:
segmented cat/sun bits, text CE, multimodal label readout (3 seeds); no comments posted."""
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
import native_r2i_label_head as I
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r2k_best_audit_results.json")
CKPT = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")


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
    text_ce = R2.text_ce(m, True, True)
    # multimodal readout 3 seeds on r200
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
        run["mean_exact"] = round(sum(run["head"].values()) / 3, 4)
        runs.append(run)
        print("seed", seed, run, flush=True)
    means = {mod: round(sum(r["head"][mod] for r in runs) / 3, 4) for mod in ("music", "video", "image")}
    res = {"note": "R2k audit of current best r200 checkpoint: segmented cat/sun + text CE + multimodal label readout 3 seeds; readout is adapter, not generative; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()),
           "cat_segmented": cat, "sun_segmented": sun, "text_dev_ce": text_ce,
           "multimodal_readout_runs": runs, "multimodal_readout_mean": means,
           "multimodal_readout_mean_exact": round(sum(means.values()) / 3, 4),
           "caveats": ["cat/sun use segment-index token adapter, not single-prompt end-to-end",
                       "multimodal is linear readout head, not generative label exact",
                       "no training-period no-field/no-dynamic control yet"]}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
