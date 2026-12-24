# -*- coding: utf-8 -*-
"""l1_fieldonly_course.py: controlled field-only curriculum experiment.
Bare 6.8M L1 weights are FROZEN. No training on dictionary/prose. Whole open
corpus is kept as a memory bank; per query only top-k 512-byte chunks are put
into the NSML field, plus the 42 KB slot summaries. Arms: empty / dict / prose
/ dict+prose / corrupt. Test: DeepSeek v4 (spent; diagnostic only).
"""
import hashlib, json, os, re, time, torch
import torch.nn.functional as F
from gate2c_v4_eval import FieldSlotFastL1, build_slots, stack_slots, toks, eval_rows

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OPEN = os.path.join(ROOT, "教材", "open_corpus")
BASE = os.path.join(HERE, "l1_bare_base_weights.pt")
CHUNK = 512


def norm(s): return re.sub(r"\s+", "", s).lower()


def bgs(s):
    s = norm(s); return {s[i:i+2] for i in range(len(s)-1)} if len(s) >= 2 else {s}


def jac(a, b):
    A = bgs(a); B = bgs(b); return len(A & B)/len(A | B) if A | B else 0.0


def load_chunks():
    dict_bytes = open(os.path.join(OPEN, "cedict_1_0_ts_utf-8_mdbg.txt"), "rb").read()
    prose_bytes = b""
    for fn in ("gutenberg_24264.txt", "gutenberg_23906.txt"):
        prose_bytes += open(os.path.join(OPEN, fn), "rb").read()
    def split(b):
        return [b[i:i+CHUNK] for i in range(0, len(b)-CHUNK+1, CHUNK)]
    return split(dict_bytes), split(prose_bytes)


def forward_extra(m, x, extra_bytes):
    """Frozen base forward; extra course bytes appended to the field only."""
    B, L = x.shape
    h = m.encoder(m.embed(x) + m.pos(torch.arange(L, device=x.device).unsqueeze(0)))
    last = h[:, -1, :]
    s = m.slot_summaries()  # 42 x D
    extra = []
    if extra_bytes:
        ids = list(extra_bytes)
        # bytes 0..255 are valid token ids; no pos table for course (base pos max 256)
        extra.append(m.embed(torch.tensor(ids, dtype=torch.long)))
    fe = torch.cat([s.unsqueeze(0)] + [e.unsqueeze(0) for e in extra], dim=1) if extra else s.unsqueeze(0)
    if fe.size(0) != B: fe = fe.expand(B, -1, -1)
    # fast weight: base's 42-slot summary W (frozen); do not add new course weights
    q0 = m.embed(x[:, 0])
    W = torch.einsum('nd,ne->de', s, s) / s.size(0)
    fast = torch.einsum('de,be->bd', W, q0)
    last = last + torch.sigmoid(m.fast_gate) * fast
    last = last + m.field_reader(last, fe)
    h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
    return m.head(m.ln(h))


def top_chunk(q, chunks, score_cache, indices):
    best = -1.0; bi = indices[0]
    for i in indices:
        sc = score_cache.get(i)
        if sc is None:
            sc = len(bgs(q) & bgs(chunks[i].decode("utf-8", "ignore"))) / max(1, len(bgs(q) | bgs(chunks[i].decode("utf-8", "ignore"))))
            score_cache[i] = sc
        if sc > best: best = sc; bi = i
    return bi, best


def main():
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    v4 = json.load(open(os.path.join(HERE, "new_holdout_v4_deepseek_frozen.json"), encoding="utf-8"))["items"]
    dict_chunks, prose_chunks = load_chunks()
    print("chunks dict", len(dict_chunks), "prose", len(prose_chunks), flush=True)
    # retrieval cache by query: top dict/prose chunk
    ret = {}
    for it in v4:
        dq = sorted(range(len(dict_chunks)), key=lambda i: jac(it["q"], dict_chunks[i].decode("utf-8", "ignore")), reverse=True)[:1]
        pq = sorted(range(len(prose_chunks)), key=lambda i: jac(it["q"], prose_chunks[i].decode("utf-8", "ignore")), reverse=True)[:1]
        ret[it["id"]] = (dq[0], pq[0])
    print("retrieval_done", flush=True)
    model = FieldSlotFastL1()
    ck = torch.load(BASE, map_location="cpu")
    model.load_state_dict(ck["state_dict"]); model.eval()
    for p in model.parameters(): p.requires_grad = False
    slots = build_slots(kb); sids, smask = stack_slots(slots)
    model._slot_ids = sids; model._slot_mask = smask
    # B baseline
    bpred = [max(range(len(kb)), key=lambda i: (jac(it["q"], kb[i]["q"]), -i)) for it in v4]
    B = eval_rows(v4, kb, sid, bpred)
    arms = {"empty": [], "dict": [], "prose": [], "dict+prose": [], "corrupt": []}
    for i, it in enumerate(v4):
        di, pi = ret[it["id"]]
        arms["empty"].append(None)
        arms["dict"].append(dict_chunks[di])
        arms["prose"].append(prose_chunks[pi])
        arms["dict+prose"].append(dict_chunks[di] + prose_chunks[pi])
        # corrupt: dict chunk from another query (wrong memory) + prose wrong
        j = (i + 7) % len(v4)
        dj, pj = ret[v4[j]["id"]]
        arms["corrupt"].append(dict_chunks[dj] + prose_chunks[pj])
    out = {"note": "Field-only controlled diagnostic: bare 6.8M L1 frozen; course only as extra NSML field chunks; no weight updates; test spent DeepSeek v4; NOT Gate2c/T2/T3",
           "base_params": sum(p.numel() for p in model.parameters()), "base_frozen": True,
           "corpus_bytes": sum(len(c) for c in dict_chunks) + sum(len(c) for c in prose_chunks),
           "chunk_bytes": CHUNK, "chunks": {"dict": len(dict_chunks), "prose": len(prose_chunks)},
           "B": {"must": B["must"], "slot": B["slot"]}, "arms": {}}
    for arm, extras in arms.items():
        pred = []
        with torch.no_grad():
            for it, ex in zip(v4, extras):
                x = torch.tensor([toks(it["q"])], dtype=torch.long)
                p = int(forward_extra(model, x, ex)[:, -1, :42].argmax(-1))
                pred.append(p)
        R = eval_rows(v4, kb, sid, pred)
        out["arms"][arm] = {"must": R["must"], "slot": R["slot"], "exact": R["exact"],
                            "items": R["items"]}
        print("ARM", arm, R["must"], R["slot"], R["exact"], flush=True)
    open(os.path.join(HERE, "l1_fieldonly_course_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("DONE", json.dumps({"B": out["B"], "arms": {k: {"must": v["must"], "slot": v["slot"]} for k, v in out["arms"].items()}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
