# -*- coding: utf-8 -*-
"""native_r2m_constrained_labels.py: R2m — closed-set constrained label decoding on the R2h
multimodal-label checkpoint (same NativeFieldDyn); candidates = train titles per modality.
This is a constrained exam adapter, not open-vocabulary generation; no comment writes."""
import json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2m_constrained_labels_results.json")
CKPT = os.path.join(HERE, "ckpt_r2h_mm", "seed20261221_trained.pt")
CHUNK = 64


def labels_for(split):
    out = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        out[mod] = [(str(c.get("title", "")), c) for c in cards if c.get("split") == split and c.get("title")]
    return out


def constrained_decode(m, prompt, candidates, max_new=40):
    m.field_ids = torch.tensor(prompt, dtype=torch.long)
    prefix = b""; out = b""
    with torch.no_grad():
        for _ in range(max_new):
            lg = m._op(m._ctx())[-1]
            allowed = set()
            for lab in candidates:
                if lab.startswith(prefix) and len(prefix) < len(lab):
                    allowed.add(lab[len(prefix)])
            if prefix in candidates:
                allowed.add(N.EOS)
            if not allowed: break
            ids = sorted(allowed)
            nxt = ids[int(torch.argmax(lg[torch.tensor(ids)]).item())]
            if nxt == N.EOS: break
            prefix += bytes([nxt]); out += bytes([nxt])
    return out.decode("utf-8", errors="ignore")


def main():
    m, _ = T.load_dyn(CKPT); m.eval()
    train = labels_for("train"); dev = labels_for("dev")
    res = {"note": "R2m closed-set constrained label decoding on R2h checkpoint; candidates=train titles; constrained adapter, not open-vocab; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()), "modalities": {}}
    for mod in ("music", "video", "image"):
        candidates = sorted(set(l for l, _ in train[mod]))
        cand_bytes = [l.encode("utf-8") for l in candidates]
        ex = 0; samples = []
        for want, c in dev[mod]:
            toks = [int(t) & 255 for t in c.get("tokens", [])][-28:]
            prompt = [N.MOD[mod][0]] + toks + [N.EOS, N.TAG_TEXT]
            got = constrained_decode(m, prompt, cand_bytes)
            if got == want: ex += 1
            if len(samples) < 3: samples.append({"want": want, "got": got})
        res["modalities"][mod] = {"dev_n": len(dev[mod]), "candidates": len(candidates),
                                  "exact": round(ex / max(1, len(dev[mod])), 4), "samples": samples}
        print(mod, res["modalities"][mod], flush=True)
    res["mean_exact"] = round(sum(res["modalities"][k]["exact"] for k in ("music", "video", "image")) / 3, 4)
    res["text_dev_ce"] = R2.text_ce(m, True, True)
    res["read_only"] = True; res["comments_posted"] = 0
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
