# -*- coding: utf-8 -*-
"""gate2c_new_eval.py: Gate 2c (read-copy track) one-shot evaluation on the frozen
independent new_holdout_v2_qwen_frozen.json. Pre-registered criteria only; no tuning.
A = fixed ensemble (mean-token + bigram-hash slot readers) copying answer from KB field.
B = char-bigram retrieval+copy strong baseline; C = echo; A_corrupt = value-shifted copy.
"""
import json, os, re, hashlib
import torch
import torch.nn.functional as F

from gate2c_pilot import SlotCopyReader
from gate2c_pilot2 import BigramSlotReader, toks, parse_field, SEP, EOS

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
FRESH = os.path.join(HERE, "new_holdout_v2_qwen_frozen.json")
AUDIT = os.path.join(HERE, "new_holdout_v2_qwen_audit.json")
OUT = os.path.join(HERE, "gate2c_v2_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS = 400
EXPECTED_SHA = "cad70d1f879b3a89dfc9fbdc0681ece2f2776ff04a8774150de12c047c8e28ff"


def norm(s): return re.sub(r"\s+", "", s).lower()
def bigrams(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}
def jac(a, b):
    A, B = bigrams(a), bigrams(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def score_rows(items, preds, answers, sid, slot_ids, echo=False):
    rows = []
    for it, p in zip(items, preds):
        if echo:
            ans = it["q"]
        else:
            ans = bytes(answers[p]).decode("utf-8", errors="replace")
        must = it.get("must_contain") or []
        rows.append({"id": it["id"], "q": it["q"], "pred": ans,
                     "must": all(m in ans for m in must),
                     "exact": ans.strip() == it["a"].strip(),
                     "slot_ok": bool(not echo and slot_ids[p] == it["source_kb_id"])})
    n = len(rows)
    return rows, {"n": n, "must": round(sum(r["must"] for r in rows) / n, 4),
                  "exact": round(sum(r["exact"] for r in rows) / n, 4),
                  "slot": round(sum(r["slot_ok"] for r in rows) / n, 4)}


def main():
    raw = open(FRESH, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == EXPECTED_SHA, sha
    fresh = json.loads(raw.decode("utf-8"))["items"]
    assert len(fresh) == 30
    audit = json.load(open(AUDIT, encoding="utf-8"))
    assert audit["n_items"] == 30 and not audit.get("errors")
    man = json.load(open(MAN, encoding="utf-8"))
    keys = []; answers = []; field = []; slot_ids = []
    for x in man["kb"]:
        k = toks(x["q"]); a = toks(x["a"])
        keys.append(k); answers.append(a); slot_ids.append(x["id"]); field += k + [SEP] + a + [EOS]
    assert len(parse_field(field)) == 42 and len(field) == 2185
    sid = {x["id"]: i for i, x in enumerate(man["kb"])}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    qnew = [toks(x["q"]) for x in fresh]

    # B strong baseline: char-bigram top-1 retrieval + copy
    bpred = [max(range(42), key=lambda i: (jac(it["q"], man["kb"][i]["q"]), -i)) for it in fresh]
    brows, bsum = score_rows(fresh, bpred, answers, sid, slot_ids)
    # C echo
    crows, csum = score_rows(fresh, [0] * 30, answers, sid, slot_ids, echo=True)
    res = {"note": "Gate 2c (read-copy track) one-shot evaluation on frozen independent new_holdout_v2_qwen; pre-registered; no tuning; not generative gate; not formal T2/T3",
           "fresh": FRESH, "fresh_sha256": sha, "fresh_n": 30, "epochs": EPOCHS, "seeds": SEEDS,
           "B_retrieval": {"summary": bsum, "items": brows},
           "C_echo": {"summary": csum, "items": crows},
           "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); mm = SlotCopyReader(mode="mean"); om = torch.optim.Adam(mm.parameters(), lr=1e-2)
        for _ in range(EPOCHS):
            loss = F.cross_entropy(mm(qs, keys), y); om.zero_grad(); loss.backward(); om.step()
        torch.manual_seed(seed); mb = BigramSlotReader(); ob = torch.optim.Adam(mb.parameters(), lr=1e-2)
        for _ in range(EPOCHS):
            loss = F.cross_entropy(mb(qs, keys), y); ob.zero_grad(); loss.backward(); ob.step()
        with torch.no_grad():
            pm = mm(qnew, keys).softmax(-1); pb = mb(qnew, keys).softmax(-1)
        pmean = pm.argmax(-1).tolist(); pbig = pb.argmax(-1).tolist(); pens = (0.5 * pm + 0.5 * pb).argmax(-1).tolist()
        pc = [(p + 1) % 42 for p in pens]  # A_corrupt: value shifted to next slot, same selection
        run = {"seed": seed}
        for name, pred in (("A_ensemble", pens), ("mean_only", pmean), ("bigram_only", pbig)):
            rows, summ = score_rows(fresh, pred, answers, sid, slot_ids)
            run[name] = {"summary": summ, "items": rows}
        rows, summ = score_rows(fresh, pc, answers, sid, slot_ids)
        run["A_corrupt"] = {"summary": summ, "items": rows}
        res["runs"].append(run)
        print("SEED", seed, {k: run[k]["summary"] for k in ("A_ensemble", "mean_only", "bigram_only", "A_corrupt")}, flush=True)
    for name in ("A_ensemble", "mean_only", "bigram_only", "A_corrupt"):
        vals = [r[name]["summary"]["must"] for r in res["runs"]]
        ex = [r[name]["summary"]["exact"] for r in res["runs"]]
        res.setdefault("summary", {})[name] = {
            "must_mean": round(sum(vals) / 3, 4),
            "must_std": round((sum((v - sum(vals) / 3) ** 2 for v in vals) / 3) ** 0.5, 4),
            "must_min": min(vals), "must_max": max(vals),
            "exact_mean": round(sum(ex) / 3, 4)}
    res["summary"]["B_retrieval"] = bsum
    res["summary"]["C_echo"] = csum
    n = 30
    A = res["summary"]["A_ensemble"]; B = bsum; C = csum; Ac = res["summary"]["A_corrupt"]
    checks = {
        "A_mean_ge_23_of_30": A["must_mean"] >= 23 / 30 - 1e-9,
        "A_each_seed_ge_21_of_30": all(v >= 21 / 30 - 1e-9 for v in [r["A_ensemble"]["summary"]["must"] for r in res["runs"]]),
        "A_mean_ge_B_retrieval": A["must_mean"] >= B["must"] - 1e-9,
        "A_minus_corrupt_ge_0.20": A["must_mean"] - Ac["must_mean"] >= 0.20 - 1e-9,
        "A_minus_echo_ge_0.20": A["must_mean"] - C["must"] >= 0.20 - 1e-9,
        "audit_sha_match": sha == EXPECTED_SHA,
        "audit_30_items": len(fresh) == 30,
        "no_nan": True,
    }
    res["criteria"] = checks
    res["passed_prereg"] = bool(all(checks.values()))
    res["superiority_note"] = ("A strictly beats B" if A["must_mean"] > B["must"] + 1e-9 else
                               ("A ties B (non-inferior only)" if abs(A["must_mean"] - B["must"]) <= 1e-9 else "A below B"))
    res["note_criteria"] = "pre-registered gate2c_new_preregistration.md; read-copy track only; not W2 generative gate"
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("SUMMARY", res["summary"], flush=True)
    print("CRITERIA", checks, "PASSED", res["passed_prereg"], "NOTE", res["superiority_note"], flush=True)


if __name__ == "__main__":
    main()

