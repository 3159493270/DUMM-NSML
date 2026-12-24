# -*- coding: utf-8 -*-
"""native_r2s_stop_head2.py: R2s — retry stop-head label decoding without treating token 0
as an automatic stop (R2q image outputs went empty). Same R2p checkpoint; no comment writes."""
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

OUT = os.path.join(HERE, "native_r2s_stop_head2_results.json")
CKPT = Q.CKPT
CHUNK = 64


def gen_stop2(m, head, prompt, max_new=48, thr=0.5):
    m.field_ids = torch.tensor(prompt, dtype=torch.long); out = []
    with torch.no_grad():
        for _ in range(max_new):
            ids = m._ctx(); h = Q.hidden_seq(m, ids)[-1]
            stop = torch.sigmoid(head(h[None]))[0, 0].item()
            if out and stop > thr: break
            lg = m._op(ids)[-1]; nxt = int(torch.argmax(lg[:256]).item())
            out.append(nxt)
            m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
    return bytes([x for x in out if x != 0]).decode("utf-8", errors="ignore").strip("\x00 ")


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    items = G.load_items("train"); head = Q.train_stop_head(m, items)
    dev = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        dev[mod] = [c for c in cards if c.get("split") == "dev"]
    res = {"note": "R2s stop-head decoding without token-0 auto-stop; R2p checkpoint; open-vocab labels; no comments posted",
           "checkpoint": CKPT, "thresholds": {}}
    for thr in (0.3, 0.5, 0.7):
        out = {}
        for mod, cards in dev.items():
            ex = 0; samples = []
            for c in cards:
                want = str(c.get("title", ""))
                toks = [int(t) & 255 for t in c.get("tokens", [])]
                tok_len = max(0, CHUNK - 4 - len(list(want.encode("utf-8"))))
                prompt = [N.MOD[mod][0]] + (toks[-tok_len:] if tok_len else []) + [N.EOS, N.TAG_TEXT]
                got = gen_stop2(m, head, prompt, 48, thr)
                if got == want: ex += 1
                if len(samples) < 3: samples.append({"want": want, "got": got})
            out[mod] = {"dev_n": len(cards), "exact": round(ex / max(1, len(cards)), 4), "samples": samples}
        out["mean_exact"] = round(sum(out[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
        res["thresholds"][str(thr)] = out
        print("thr", thr, "mean", out["mean_exact"], {k: out[k]["exact"] for k in ("music", "video", "image")}, flush=True)
    res["text_dev_ce"] = R2.text_ce(m, True, True); res["read_only"] = True; res["comments_posted"] = 0
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
