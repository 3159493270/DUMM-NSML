# -*- coding: utf-8 -*-
"""loop_L2_eval.py: one-shot L2 evaluation on loop_fresh25.json (actual 24 items).
Methods: retrieval baseline, single-head mean, single-head bigram, fixed ensemble.
Also reports slot diagnostic (pred slot == source_kb_id). 3 seeds; no tuning; NOT Gate2c."""
import json, os, re
import torch
import torch.nn.functional as F

from gate2c_pilot import SlotCopyReader
from gate2c_pilot2 import BigramSlotReader, toks, parse_field, SEP, EOS

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
FRESH = os.path.join(HERE, "loop_fresh25.json")
OUT = os.path.join(HERE, "loop_L2_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS = 400


def norm(s): return re.sub(r"\s+", "", s).lower()
def bg(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}
def jac(a, b):
    A, B = bg(a), bg(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def score_rows(items, preds, answers, sid, slot_ids):
    rows = []
    for it, p in zip(items, preds):
        ans = bytes(answers[p]).decode("utf-8", errors="replace")
        must = it.get("must_contain") or []
        rows.append({"id": it["id"], "q": it["q"], "pred": ans,
                     "must": all(m in ans for m in must),
                     "exact": ans.strip() == it["a"].strip(),
                     "slot_ok": int(slot_ids[p] == it["source_kb_id"])})
    n = len(rows)
    return rows, {"n": n, "must": round(sum(r["must"] for r in rows) / n, 4),
                  "exact": round(sum(r["exact"] for r in rows) / n, 4),
                  "slot": round(sum(r["slot_ok"] for r in rows) / n, 4)}


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    fresh = json.load(open(FRESH, encoding="utf-8"))["items"]
    assert len(fresh) == 24
    keys = []; answers = []; field = []; slot_ids = []
    for x in man["kb"]:
        k = toks(x["q"]); a = toks(x["a"])
        keys.append(k); answers.append(a); slot_ids.append(x["id"]); field += k + [SEP] + a + [EOS]
    assert len(parse_field(field)) == 42 and len(field) == 2185
    sid = {x["id"]: i for i, x in enumerate(man["kb"])}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    q25 = [toks(x["q"]) for x in fresh]

    # retrieval baseline
    rpred = []
    for it in fresh:
        best = max(range(42), key=lambda i: (jac(it["q"], man["kb"][i]["q"]), -i))
        rpred.append(best)
    rrows, rsum = score_rows(fresh, rpred, answers, sid, slot_ids)
    out = {"note": "Loop L2 one-shot on loop_fresh25.json (24 items; agent-authored, not official); slot diagnostic included; not Gate2c",
           "fresh": FRESH, "epochs": EPOCHS, "seeds": SEEDS, "retrieval": {"summary": rsum, "items": rrows}, "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); mm = SlotCopyReader(mode="mean"); om = torch.optim.Adam(mm.parameters(), lr=1e-2)
        for _ in range(EPOCHS):
            loss = F.cross_entropy(mm(qs, keys), y); om.zero_grad(); loss.backward(); om.step()
        torch.manual_seed(seed); mb = BigramSlotReader(); ob = torch.optim.Adam(mb.parameters(), lr=1e-2)
        for _ in range(EPOCHS):
            loss = F.cross_entropy(mb(qs, keys), y); ob.zero_grad(); loss.backward(); ob.step()
        with torch.no_grad():
            pm = mm(q25, keys).softmax(-1); pb = mb(q25, keys).softmax(-1)
        pmean = pm.argmax(-1).tolist(); pbig = pb.argmax(-1).tolist(); pens = (0.5 * pm + 0.5 * pb).argmax(-1).tolist()
        run = {"seed": seed}
        for name, pred in (("mean", pmean), ("bigram", pbig), ("ensemble", pens)):
            rows, summ = score_rows(fresh, pred, answers, sid, slot_ids)
            run[name] = {"summary": summ, "items": rows}
        out["runs"].append(run)
        print("SEED", seed, {k: run[k]["summary"] for k in ("mean", "bigram", "ensemble")}, flush=True)
    for name in ("mean", "bigram", "ensemble"):
        ms = [r[name]["summary"]["must"] for r in out["runs"]]
        ss = [r[name]["summary"]["slot"] for r in out["runs"]]
        out.setdefault("summary", {})[name] = {"must_mean": round(sum(ms) / 3, 4),
                                               "must_std": round((sum((x - sum(ms) / 3) ** 2 for x in ms) / 3) ** 0.5, 4),
                                               "slot_mean": round(sum(ss) / 3, 4)}
    out["summary"]["retrieval"] = rsum
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("RETRIEVAL", rsum, flush=True)
    print("SUMMARY", out["summary"], flush=True)


if __name__ == "__main__":
    main()
