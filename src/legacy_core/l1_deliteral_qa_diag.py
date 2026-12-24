# -*- coding: utf-8 -*-
"""l1_deliteral_qa_diag.py: diagnostic: 6.8M-class L1 question-only slot reader
on de-literal diagnostic (24 items), trained on 94 KB train queries. NOT Gate2c.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_memory_longctx_diag import TAG

HERE = os.path.dirname(os.path.abspath(__file__))


def toks(s): return list(s.encode("utf-8"))


def main():
    torch.manual_seed(20261251)
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    train = man["train_queries"]
    tr_x = [toks(x["prompt"]) for x in train]
    tr_y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    diag = json.load(open(os.path.join(HERE, "diag_deliteral_manual_v1.json"), encoding="utf-8"))["items"]
    dv_x = [toks(x["q"]) for x in diag]
    dv_y = torch.tensor([sid[x["source_kb_id"]] for x in diag], dtype=torch.long)
    model = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        idx = torch.randint(0, len(tr_x), (16,))
        qs = [tr_x[int(i)] for i in idx]
        maxlen = max(len(q) for q in qs)
        pad = torch.zeros((len(qs), maxlen), dtype=torch.long)
        for j, q in enumerate(qs): pad[j, :len(q)] = torch.tensor(q, dtype=torch.long)
        logits = model(pad, None, use_pos_query=False)[:, -1, :42]
        loss = F.cross_entropy(logits, tr_y[idx])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval(); ok=m=0; rows=[]
    with torch.no_grad():
        for q, y, it in zip(dv_x, dv_y, diag):
            x = torch.tensor([q], dtype=torch.long)
            p = int(model(x, None, use_pos_query=False)[:, -1, :42].argmax(-1))
            ans = kb[p]["a"]
            must = all(s in ans for s in it["must_contain"])
            slot = p == int(y)
            ok += int(slot); m += int(must)
            rows.append({"id": it["id"], "pred_slot": kb[p]["id"], "true_slot": it["source_kb_id"], "slot_ok": bool(slot), "must": bool(must), "pred": ans})
    out = {"note": "L1 question-only slot reader diagnostic on manual de-literal set; NOT Gate2c; B reference .0833 must/.0417 slot",
           "params": sum(p.numel() for p in model.parameters()), "steps": steps,
           "elapsed_s": round(time.time() - t0, 1), "n": len(diag),
           "must": round(m / len(diag), 4), "slot": round(ok / len(diag), 4),
           "B_must": 0.0833, "B_slot": 0.0417, "rows": rows}
    open(os.path.join(HERE, "l1_deliteral_qa_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("params", "steps", "elapsed_s", "n", "must", "slot", "B_must", "B_slot")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
