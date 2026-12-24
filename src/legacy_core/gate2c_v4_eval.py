# -*- coding: utf-8 -*-
"""gate2c_v4_eval.py: pre-registered Gate 2c v4 (DeepSeek v4 de-literal holdout).
A = FieldSlotFastL1: 42-slot summary field read + Hebbian fast weight; 3 seeds.
B=0-param char-bigram; C=echo; A_corrupt=next slot.
"""
import hashlib, json, os, re, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V

HERE = os.path.dirname(os.path.abspath(__file__))
HOLDOUT = os.path.join(HERE, "new_holdout_v4_deepseek_frozen.json")
AUDIT = os.path.join(HERE, "new_holdout_v4_deepseek_audit.json")
SEEDS = [20261281, 20261282, 20261283]
STEPS = 2000
EXPECTED_SHA = "076a1dd0c78d35c91dd6f587c265eb89369b00d9d36fa93d97d7731a39e7b062"


def norm(s): return re.sub(r"\s+", "", s).lower()


def bg(s):
    s = norm(s)
    return {s[i:i+2] for i in range(len(s)-1)} if len(s) >= 2 else {s}


def jac(a, b):
    A, B = bg(a), bg(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def toks(s): return list(s.encode("utf-8"))


def build_slots(kb):
    return [toks(x["q"]) + [1] + toks(x["a"]) + [260] for x in kb]


def stack_slots(slots):
    lens = [len(s) for s in slots]; mx = max(lens)
    ids = torch.zeros((len(slots), mx), dtype=torch.long)
    mask = torch.zeros((len(slots), mx), dtype=torch.float)
    for i, s in enumerate(slots):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long); mask[i, :len(s)] = 1.0
    return ids, mask


class FieldSlotFastL1(L1FieldCandidate):
    def __init__(self):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.fast_gate = torch.nn.Parameter(torch.tensor(0.0))

    def slot_summaries(self):
        ids = self._slot_ids.to(self.embed.weight.device); mask = self._slot_mask.to(self.embed.weight.device)
        emb = self.embed(ids) * mask.unsqueeze(-1)
        s = emb.sum(1) / mask.sum(1, keepdim=True).clamp_min(1.0)
        return s + self.pos(torch.arange(s.size(0), device=s.device))

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        s = self.slot_summaries()
        q0 = self.embed(x[:, 0])
        W = torch.einsum('nd,ne->de', s, s) / s.size(0)
        fast = torch.einsum('de,be->bd', W, q0)
        last = last + torch.sigmoid(self.fast_gate) * fast
        fe = s.unsqueeze(0).expand(B, -1, -1)
        qvec = self.pos(x[:, 0]) if use_pos_query else last
        last = last + self.field_reader(qvec, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def eval_rows(items, kb, sid, pred):
    rows = []
    for it, p in zip(items, pred):
        ans = kb[p]["a"]
        rows.append({"id": it["id"], "q": it["q"], "source_kb_id": it["source_kb_id"],
                     "pred_slot": kb[p]["id"], "pred": ans,
                     "must": all(m in ans for m in it["must_contain"]),
                     "exact": ans == it["a"], "slot_ok": kb[p]["id"] == it["source_kb_id"]})
    n = len(rows)
    return {"items": rows, "n": n,
            "must": round(sum(x["must"] for x in rows)/n, 4),
            "exact": round(sum(x["exact"] for x in rows)/n, 4),
            "slot": round(sum(x["slot_ok"] for x in rows)/n, 4)}


def main():
    data = open(HOLDOUT, "rb").read(); sha = hashlib.sha256(data).hexdigest()
    items = json.loads(data.decode("utf-8"))["items"]
    audit = json.load(open(AUDIT, encoding="utf-8"))
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    slots = build_slots(kb); sids, smask = stack_slots(slots)
    train = man["train_queries"]
    tr_x = [toks(x["prompt"]) for x in train]
    tr_y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    dv_x = [toks(x["q"]) for x in items]
    dv_y = torch.tensor([sid[x["source_kb_id"]] for x in items], dtype=torch.long)
    b_pred = [max(range(len(kb)), key=lambda i: (jac(it["q"], kb[i]["q"]), -i)) for it in items]
    B = eval_rows(items, kb, sid, b_pred)
    c_rows = []
    for it in items:
        ans = it["q"]
        c_rows.append({"id": it["id"], "q": it["q"], "source_kb_id": it["source_kb_id"], "pred": ans,
                       "must": all(m in ans for m in it["must_contain"]), "exact": ans == it["a"], "slot_ok": False})
    C = {"items": c_rows, "n": len(items),
         "must": round(sum(x["must"] for x in c_rows)/len(items), 4),
         "exact": round(sum(x["exact"] for x in c_rows)/len(items), 4), "slot": 0.0}
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = FieldSlotFastL1(); model._slot_ids = sids; model._slot_mask = smask
        opt = torch.optim.Adam(model.parameters(), lr=5e-4)
        t0 = time.time()
        for step in range(STEPS):
            idx = torch.randint(0, len(tr_x), (16,))
            qs = [tr_x[int(i)] for i in idx]
            ml = max(len(q) for q in qs)
            pad = torch.zeros((len(qs), ml), dtype=torch.long)
            for j, q in enumerate(qs): pad[j, :len(q)] = torch.tensor(q, dtype=torch.long)
            logits = model(pad, None, use_pos_query=False)[:, -1, :42]
            loss = F.cross_entropy(logits, tr_y[idx])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            pred = []
            for q in dv_x:
                x = torch.tensor([q], dtype=torch.long)
                pred.append(int(model(x, None, use_pos_query=False)[:, -1, :42].argmax(-1)))
        A = eval_rows(items, kb, sid, pred)
        A_corrupt = eval_rows(items, kb, sid, [(p + 1) % len(kb) for p in pred])
        runs.append({"seed": seed, "A": A, "A_corrupt": A_corrupt, "elapsed_s": round(time.time() - t0, 1),
                     "params": sum(p.numel() for p in model.parameters()),
                     "fast_gate_sigmoid": round(float(torch.sigmoid(model.fast_gate)), 4)})
        print("SEED", seed, A["must"], A["slot"], "corrupt", A_corrupt["must"], "t", runs[-1]["elapsed_s"], flush=True)
    def mean(runkey, k): return round(sum(r[runkey][k] for r in runs)/len(runs), 4)
    summary = {"A": {k: mean("A", k) for k in ("must", "exact", "slot")},
               "A_corrupt": {k: mean("A_corrupt", k) for k in ("must", "exact", "slot")},
               "B": {k: B[k] for k in ("must", "exact", "slot")},
               "C": {k: C[k] for k in ("must", "exact", "slot")}}
    criteria = {
        "B_lt_0.5": B["must"] < 0.5,
        "A_mean_gt_B": summary["A"]["must"] > summary["B"]["must"],
        "A_mean_ge_0.5": summary["A"]["must"] >= 0.5,
        "A_minus_corrupt_ge_0.20": summary["A"]["must"] - summary["A_corrupt"]["must"] >= 0.20,
        "A_minus_echo_ge_0.20": summary["A"]["must"] - summary["C"]["must"] >= 0.20,
        "audit_sha_match": sha == EXPECTED_SHA and audit.get("sha256") == sha,
        "audit_30_items": audit.get("n_items") == 30 and len(items) == 30,
        "no_nan": all(r["A"]["must"] == r["A"]["must"] for r in runs),
    }
    passed = all(criteria.values())
    out = {"note": "Gate 2c v4 pre-registered; FieldSlotFastL1: 42-slot field summaries + FieldTokenReader + Hebbian fast weight; DeepSeek v4 holdout; NOT full L1/T2/T3",
           "fresh": os.path.basename(HOLDOUT), "fresh_sha256": sha, "fresh_n": len(items),
           "seeds": SEEDS, "steps": STEPS, "params": runs[0]["params"],
           "B": B, "C": C, "runs": runs, "summary": summary,
           "criteria": criteria, "passed_prereg": passed,
           "superiority_note": "A above B" if summary["A"]["must"] > summary["B"]["must"] else ("A below B" if summary["A"]["must"] < summary["B"]["must"] else "tie")}
    open(os.path.join(HERE, "gate2c_v4_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("SUMMARY", json.dumps({"summary": summary, "criteria": criteria, "passed": passed, "note": out["superiority_note"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
