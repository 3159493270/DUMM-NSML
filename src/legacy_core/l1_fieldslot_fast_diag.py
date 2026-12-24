# -*- coding: utf-8 -*-
"""l1_fieldslot_fast_diag.py: diagnostic 6.8M-class L1 with a real field read
(42 KB slots -> 42 slot summaries -> FieldTokenReader) + Hebbian fast weight
over the same slot summaries. field=None only removed; no truncation of KB.
Trained on 94 KB train queries; tested on manual de-literal diagnostic (24).
NOT Gate2c; 1 seed; CPU; no field 2185-token raw sequence (slot summaries).
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V

HERE = os.path.dirname(os.path.abspath(__file__))


def toks(s): return list(s.encode("utf-8"))


def build_slots(kb):
    slots = []
    for x in kb:
        slots.append(toks(x["q"]) + [1] + toks(x["a"]) + [260])
    return slots


def stack_slots(slots):
    lens = [len(s) for s in slots]
    mx = max(lens)
    ids = torch.zeros((len(slots), mx), dtype=torch.long)
    mask = torch.zeros((len(slots), mx), dtype=torch.float)
    for i, s in enumerate(slots):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1.0
    return ids, mask


class FieldSlotFastL1(L1FieldCandidate):
    def __init__(self):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.fast_gate = torch.nn.Parameter(torch.tensor(0.0))

    def slot_summaries(self):
        ids = self._slot_ids.to(self.embed.weight.device)
        mask = self._slot_mask.to(self.embed.weight.device)
        emb = self.embed(ids) * mask.unsqueeze(-1)
        s = emb.sum(1) / mask.sum(1, keepdim=True).clamp_min(1.0)
        s = s + self.pos(torch.arange(s.size(0), device=s.device))
        return s

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        # x: [B,L] question; field is self._slot_ids/_slot_mask (42 slots)
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        s = self.slot_summaries()  # [42,D]
        # Hebbian fast weight over slot summaries (key+answer content)
        q0 = self.embed(x[:, 0])
        W = torch.einsum('nd,ne->de', s, s) / s.size(0)
        fast = torch.einsum('de,be->bd', W, q0)
        last = last + torch.sigmoid(self.fast_gate) * fast
        # static field read: cross-attend query to all 42 slot summaries
        fe = s.unsqueeze(0).expand(B, -1, -1)
        qvec = self.pos(x[:, 0]) if use_pos_query else last
        last = last + self.field_reader(qvec, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def main():
    torch.manual_seed(20261271)
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    slots = build_slots(kb)
    ids, mask = stack_slots(slots)
    train = man["train_queries"]
    tr_x = [toks(x["prompt"]) for x in train]
    tr_y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    diag = json.load(open(os.path.join(HERE, "diag_deliteral_manual_v1.json"), encoding="utf-8"))["items"]
    dv_x = [toks(x["q"]) for x in diag]
    dv_y = torch.tensor([sid[x["source_kb_id"]] for x in diag], dtype=torch.long)
    model = FieldSlotFastL1()
    model._slot_ids = ids; model._slot_mask = mask
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        idx = torch.randint(0, len(tr_x), (16,))
        qs = [tr_x[int(i)] for i in idx]
        ml = max(len(q) for q in qs)
        pad = torch.zeros((len(qs), ml), dtype=torch.long)
        for j, q in enumerate(qs): pad[j, :len(q)] = torch.tensor(q, dtype=torch.long)
        logits = model(pad, None, use_pos_query=False)[:, -1, :42]
        loss = F.cross_entropy(logits, tr_y[idx])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval(); okm = oks = 0; rows = []
    with torch.no_grad():
        for q, y, it in zip(dv_x, dv_y, diag):
            x = torch.tensor([q], dtype=torch.long)
            p = int(model(x, None, use_pos_query=False)[:, -1, :42].argmax(-1))
            ans = kb[p]["a"]
            must = all(m in ans for m in it["must_contain"]); slot = p == int(y)
            okm += int(must); oks += int(slot)
            rows.append({"id": it["id"], "pred_slot": kb[p]["id"], "true_slot": it["source_kb_id"],
                         "slot_ok": bool(slot), "must": bool(must), "pred": ans})
    out = {"note": "Diagnostic: 6.8M L1 with 42-slot field summaries + FieldTokenReader + Hebbian fast weight; 1 seed; manual de-literal 24; NOT Gate2c; B .0833/.0417",
           "params": sum(p.numel() for p in model.parameters()), "steps": steps,
           "elapsed_s": round(time.time() - t0, 1), "n": len(diag),
           "must": round(okm / len(diag), 4), "slot": round(oks / len(diag), 4),
           "B_must": 0.0833, "B_slot": 0.0417,
           "fast_gate_sigmoid": round(float(torch.sigmoid(model.fast_gate)), 4),
           "field_slots": 42, "field_tokens_total": sum(len(s) for s in slots),
           "rows": rows}
    open(os.path.join(HERE, "l1_fieldslot_fast_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("params", "steps", "elapsed_s", "n", "must", "slot", "fast_gate_sigmoid", "field_slots", "field_tokens_total")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
