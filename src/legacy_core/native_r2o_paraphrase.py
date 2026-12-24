# -*- coding: utf-8 -*-
"""native_r2o_paraphrase.py: R2o — test whether R2n single-prompt bit readout is prompt memorization
or paraphrase generalization: train head on base prompt only, test paraphrases/negative sun.
No comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r2o_paraphrase_results.json")
CKPT = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")


def p(s): return [N.TAG_TEXT] + list(s.encode("utf-8"))


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    cb = torch.tensor(E.img_bits(os.path.join(HERE, "asst_cat_crop.png")), dtype=torch.float32)
    sb = torch.tensor(E.img_bits(os.path.join(HERE, "sun_emoji.png")), dtype=torch.float32)
    cat_prompts = {"base": "画猫", "please": "请画猫", "one": "画一只猫", "noun": "猫", "space": "画 猫"}
    sun_prompts = {"base": "这是太阳", "sun": "太阳", "moonq": "这是月亮", "moon": "月亮"}
    hc_base = J.hidden(m, p("画猫")); hs_base = J.hidden(m, p("这是太阳"))
    cat_head = nn.Linear(N.D, 1024); sun_head = nn.Linear(N.D, 1024)
    Xc = torch.stack([hc_base]); Xs = torch.stack([hs_base])
    oc = torch.optim.Adam(cat_head.parameters(), lr=1e-2); os_ = torch.optim.Adam(sun_head.parameters(), lr=1e-2)
    for step in range(800):
        lc = F.binary_cross_entropy_with_logits(cat_head(Xc), cb[None]); oc.zero_grad(); lc.backward(); oc.step()
        ls = F.binary_cross_entropy_with_logits(sun_head(Xs), sb[None]); os_.zero_grad(); ls.backward(); os_.step()
    res = {"note": "R2o single-prompt bit readout paraphrase probe; r200 hidden; head trained on base prompt only; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()), "cat": {}, "sun": {}}
    with torch.no_grad():
        for name, text in cat_prompts.items():
            h = J.hidden(m, p(text)); pr = (cat_head(h[None]) > 0).int()[0]; t = cb.int()
            tp = int((pr & t).sum()); fp = int((pr & (1 - t)).sum()); fn = int(((1 - pr) & t).sum())
            res["cat"][name] = {"prompt": text, "bit_acc": round(float((pr == t).float().mean()), 4),
                                 "iou": round(tp / max(1, tp + fp + fn), 4),
                                 "exact": bool(pr.eq(t).all()), "cos_to_base": round(float(F.cosine_similarity(h[None], hc_base[None]).item()), 4)}
        for name, text in sun_prompts.items():
            h = J.hidden(m, p(text)); pr = (sun_head(h[None]) > 0).int()[0]; t = sb.int()
            tp = int((pr & t).sum()); fp = int((pr & (1 - t)).sum()); fn = int(((1 - pr) & t).sum())
            res["sun"][name] = {"prompt": text, "bit_acc": round(float((pr == t).float().mean()), 4),
                                 "iou": round(tp / max(1, tp + fp + fn), 4),
                                 "exact": bool(pr.eq(t).all()), "cos_to_base": round(float(F.cosine_similarity(h[None], hs_base[None]).item()), 4)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
