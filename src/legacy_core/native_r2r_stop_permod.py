# -*- coding: utf-8 -*-
"""native_r2r_stop_permod.py: R2r — per-modality stop heads on R2p hidden; open-vocab label exact.
No backbone update, no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2g_multimodal_label as G
import native_r2q_stop_head as Q

OUT = os.path.join(HERE, "native_r2r_stop_permod_results.json")
CKPT = Q.CKPT
CHUNK = 64


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    train_all = G.load_items("train")
    res = {"note": "R2r per-modality stop head on frozen R2p hidden; open-vocab label exact; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()), "modalities": {}}
    for mod in ("music", "video", "image"):
        tr = [it for it in train_all if it[3] == mod]
        head = Q.train_stop_head(m, tr)
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        dev = [c for c in cards if c.get("split") == "dev"]
        best = None; thresholds = {}
        for thr in (0.2, 0.3, 0.5, 0.7, 0.9):
            ex = 0; samples = []
            for c in dev:
                want = str(c.get("title", ""))
                toks = [int(t) & 255 for t in c.get("tokens", [])]
                tok_len = max(0, CHUNK - 4 - len(list(want.encode("utf-8"))))
                prompt = [tag] + (toks[-tok_len:] if tok_len else []) + [N.EOS, N.TAG_TEXT]
                got = Q.gen_stop(m, head, prompt, 48, thr)
                if got == want: ex += 1
                if len(samples) < 2: samples.append({"want": want, "got": got})
            thresholds[str(thr)] = {"exact": round(ex / max(1, len(dev)), 4), "samples": samples}
            if best is None or thresholds[str(thr)]["exact"] > thresholds[str(best)]["exact"]:
                best = thr
        res["modalities"][mod] = {"dev_n": len(dev), "best_threshold": best,
                                  "best_exact": thresholds[str(best)]["exact"],
                                  "thresholds": thresholds}
        print(mod, "best", best, thresholds[str(best)]["exact"], flush=True)
    res["mean_best_exact"] = round(sum(res["modalities"][k]["best_exact"] for k in ("music", "video", "image")) / 3, 4)
    res["text_dev_ce"] = R2.text_ce(m, True, True)
    res["read_only"] = True; res["comments_posted"] = 0
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
