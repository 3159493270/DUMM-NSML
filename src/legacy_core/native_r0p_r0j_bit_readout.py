# -*- coding: utf-8 -*-
"""native_r0p_r0j_bit_readout.py: R0p — 3-seed single-prompt 1,024-bit readout heads on R0j
checkpoints (base + paraphrase + moon negative); adapter, not free generation; no comments posted."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0p_r0j_bit_readout_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def p(s): return [N.TAG_TEXT] + list(s.encode("utf-8"))


def main():
    cb = torch.tensor(E.img_bits(os.path.join(HERE, "asst_cat_crop.png")), dtype=torch.float32)
    sb = torch.tensor(E.img_bits(os.path.join(HERE, "sun_emoji.png")), dtype=torch.float32)
    res = {"note": "R0p 3-seed single-prompt bit readout on R0j checkpoints; adapter; no comments posted", "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        hc = J.hidden(m, p("画猫")); hs = J.hidden(m, p("这是太阳"))
        ch = nn.Linear(N.D, 1024); sh = nn.Linear(N.D, 1024)
        oc = torch.optim.Adam(ch.parameters(), lr=1e-2); os_ = torch.optim.Adam(sh.parameters(), lr=1e-2)
        for step in range(800):
            lc = F.binary_cross_entropy_with_logits(ch(hc[None]), cb[None]); oc.zero_grad(); lc.backward(); oc.step()
            ls = F.binary_cross_entropy_with_logits(sh(hs[None]), sb[None]); os_.zero_grad(); ls.backward(); os_.step()
        def ev(head, prompt, target):
            with torch.no_grad():
                h = J.hidden(m, p(prompt)); pr = (head(h[None]) > 0).int()[0]; t = target.int()
                tp = int((pr & t).sum()); fp = int((pr & (1 - t)).sum()); fn = int(((1 - pr) & t).sum())
                return {"bit_acc": round(float((pr == t).float().mean()), 4),
                        "iou": round(tp / max(1, tp + fp + fn), 4), "exact": bool(pr.eq(t).all())}
        run = {"seed": seed,
               "cat": {"base": ev(ch, "画猫", cb), "please": ev(ch, "请画猫", cb), "noun": ev(ch, "猫", cb)},
               "sun": {"base": ev(sh, "这是太阳", sb), "sun": ev(sh, "太阳", sb),
                       "moon": ev(sh, "这是月亮", sb), "moon2": ev(sh, "月亮", sb)}}
        res["runs"].append(run)
        print(seed, "cat", run["cat"]["base"]["exact"], "sun", run["sun"]["base"]["exact"], "moon_as_sun", run["sun"]["moon"]["exact"], flush=True)
    def mean(path):
        vals = []
        for r in res["runs"]:
            x = r
            for k in path: x = x[k]
            vals.append(float(x["bit_acc"] if isinstance(x, dict) else x))
        return round(sum(vals) / len(vals), 4)
    res["mean_bit_acc"] = {
        "cat_base": mean(["cat", "base"]), "cat_please": mean(["cat", "please"]), "cat_noun": mean(["cat", "noun"]),
        "sun_base": mean(["sun", "base"]), "sun_sun": mean(["sun", "sun"]),
        "sun_moonq": mean(["sun", "moon"]), "sun_moon": mean(["sun", "moon2"])}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res["mean_bit_acc"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
