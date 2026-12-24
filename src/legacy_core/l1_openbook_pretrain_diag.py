# -*- coding: utf-8 -*-
"""l1_openbook_pretrain_diag.py: 6.8M byte-level L1 pretrained on whole
open-source dictionary + Project Gutenberg Chinese books, then QA slot
fine-tune and v4 diagnostic. NOT Gate2c/T2/T3; 1 seed.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from gate2c_v4_eval import FieldSlotFastL1, build_slots, stack_slots, eval_rows, toks

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OPEN = os.path.join(ROOT, "教材", "open_corpus")


def main():
    torch.manual_seed(20261301)
    # whole open-source corpus: CC-CEDICT + Gutenberg Chinese books
    parts = []
    for fn in ("cedict_1_0_ts_utf-8_mdbg.txt", "gutenberg_24264.txt", "gutenberg_23906.txt"):
        p = os.path.join(OPEN, fn)
        b = open(p, "rb").read()
        parts.append(b)
        print("corpus", fn, len(b), flush=True)
    raw = b"\n".join(parts)
    print("corpus_total_bytes", len(raw), flush=True)
    # pretrain L1 base on next-byte LM
    base = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    opt = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 1000; B = 8; L = 128
    for step in range(steps):
        xs = []
        for _ in range(B):
            s = int(torch.randint(0, len(raw) - L - 1, (1,)).item())
            xs.append(list(raw[s:s + L + 1]))
        t = torch.tensor(xs, dtype=torch.long)
        logits = base(t[:, :-1], None)
        loss = F.cross_entropy(logits.reshape(-1, V), t[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt.step()
        if step % 200 == 0 or step == steps - 1:
            print("LM", step, round(float(loss.detach()), 4), flush=True)
    # QA fine-tune with field/fast
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    slots = build_slots(kb); sids, smask = stack_slots(slots)
    train = man["train_queries"]
    tr_x = [toks(x["prompt"]) for x in train]
    tr_y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    v4 = json.load(open(os.path.join(HERE, "new_holdout_v4_deepseek_frozen.json"), encoding="utf-8"))["items"]
    dv_x = [toks(x["q"]) for x in v4]; dv_y = torch.tensor([sid[x["source_kb_id"]] for x in v4], dtype=torch.long)
    model = FieldSlotFastL1(); model._slot_ids = sids; model._slot_mask = smask
    sd = base.state_dict()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("load_pretrained_missing", len(missing), "unexpected", len(unexpected), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    for step in range(2000):
        idx = torch.randint(0, len(tr_x), (16,))
        qs = [tr_x[int(i)] for i in idx]
        ml = max(len(q) for q in qs)
        pad = torch.zeros((len(qs), ml), dtype=torch.long)
        for j, q in enumerate(qs): pad[j, :len(q)] = torch.tensor(q, dtype=torch.long)
        logits = model(pad, None, use_pos_query=False)[:, -1, :42]
        loss = F.cross_entropy(logits, tr_y[idx])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 500 == 0 or step == 1999:
            print("QA", step, round(float(loss.detach()), 4), flush=True)
    model.eval(); pred = []
    with torch.no_grad():
        for q in dv_x:
            x = torch.tensor([q], dtype=torch.long)
            pred.append(int(model(x, None, use_pos_query=False)[:, -1, :42].argmax(-1)))
    A = eval_rows(v4, kb, sid, pred)
    Ac = eval_rows(v4, kb, sid, [(p + 1) % len(kb) for p in pred])
    # diagnostic B (same as before)
    import re
    def norm(s): return re.sub(r"\s+", "", s).lower()
    def bg(s):
        s = norm(s); return {s[i:i+2] for i in range(len(s)-1)} if len(s) >= 2 else {s}
    def jac(a, b):
        A_ = bg(a); B_ = bg(b); return len(A_ & B_)/len(A_ | B_) if A_ | B_ else 0.0
    bp = [max(range(len(kb)), key=lambda i: (jac(it["q"], kb[i]["q"]), -i)) for it in v4]
    Bm = eval_rows(v4, kb, sid, bp)
    out = {"note": "Diagnostic: 6.8M byte-level L1 pretrained on whole open-source CC-CEDICT + Gutenberg books, then QA field/fast; test spent DeepSeek v4; NOT Gate2c/T2/T3",
           "corpus_bytes": len(raw), "pretrain_steps": steps, "qa_steps": 2000,
           "params": sum(p.numel() for p in model.parameters()),
           "elapsed_s": round(time.time()-t0, 1), "n": len(v4),
           "must": A["must"], "slot": A["slot"], "A_corrupt_must": Ac["must"],
           "B_must": Bm["must"], "B_slot": Bm["slot"],
           "rows": A["items"]}
    open(os.path.join(HERE, "l1_openbook_pretrain_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: out[k] for k in ("params", "corpus_bytes", "elapsed_s", "must", "slot", "A_corrupt_must", "B_must", "B_slot")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
