# -*- coding: utf-8 -*-
"""native_r2f_multimodal_eval.py: final multimodal label exam on the best R2f-replay checkpoint.
Read-only eval; no training, no comments posted."""
import json, os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2f_multimodal_eval_results.json")
CKPT = os.path.join(HERE, "ckpt_r2f_replay", "seed20261221_trained.pt")


def main():
    m, _ = T.load_dyn(CKPT)
    out = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        items = [c for c in cards if c.get("split") == "dev"]
        ex = 0; samples = []
        for c in items:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            ids = E.gen_text(m, [tag] + toks + [N.EOS, N.TAG_TEXT], max_new=24)
            got = bytes([x for x in ids if 0 <= x < 256]).decode("utf-8", errors="ignore").strip("\x00 ")
            want = str(c.get("title", ""))
            if got == want: ex += 1
            if len(samples) < 3: samples.append({"want": want, "got": got})
        out[mod] = {"n": len(items), "exact": round(ex / max(1, len(items)), 4), "samples": samples}
    out["mean_exact"] = round(sum(out[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
    out["text_dev_ce"] = R2.text_ce(m, True, True)
    out["checkpoint"] = CKPT; out["active_neurons"] = int(m.dyn_active.sum())
    out["note"] = "final multimodal label exam on R2f-replay checkpoint; read-only, no training, no comments posted"
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
