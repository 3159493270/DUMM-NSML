# -*- coding: utf-8 -*-
"""gate2c_baselines.py: strong non-oracle baselines for Gate 2c (manifest v1).
Retrieval top-1 char-bigram Jaccard copy; echo; constant answer. No training.
Output: gate2c_baseline_results.json."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
OUT = os.path.join(HERE, "gate2c_baseline_results.json")


def norm(s):
    return re.sub(r"\s+", "", s).lower()


def bigrams(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}


def jaccard(a, b):
    A, B = bigrams(a), bigrams(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def score_answer(item, text):
    must = item.get("must_contain") or []
    return {
        "must_contain": all(m in text for m in must),
        "exact": text.strip() == (item.get("answer") or "").strip(),
    }


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    kb = man["kb"]
    splits = {"P17": man["P17"], "R15": man["R15"], "clean32": man["clean32"], "fam_clean": man["fam_clean"]}
    out = {"note": "Gate 2c non-oracle baselines on gate2c_manifest.json; no training; not a gate", "splits": {}}
    for split, items in splits.items():
        rows = []
        for it in items:
            q = it.get("prompt") or it.get("q")
            best = max(kb, key=lambda k: (jaccard(q, k["q"]), -kb.index(k)))
            score = jaccard(q, best["q"])
            ret = score_answer(it, best["a"])
            echo = score_answer(it, q)
            rows.append({"id": it["id"], "q": q, "gold": it.get("answer", it.get("a")),
                         "must_contain": it.get("must_contain"),
                         "retrieved_slot": best["id"], "retrieved_q": best["q"],
                         "retrieved_a": best["a"], "sim": round(score, 4),
                         "retrieval_must": ret["must_contain"], "retrieval_exact": ret["exact"],
                         "echo_must": echo["must_contain"], "echo_exact": echo["exact"]})
        # constant answer = KB answer covering most items' must_contain in this split (published as baseline, not input)
        cands = []
        for k in kb:
            n = sum(1 for it in items if (it.get("must_contain") or []) and all(m in k["a"] for m in it["must_contain"]))
            cands.append((n, k["id"], k["a"]))
        best_c = max(cands)
        n = len(items)
        out["splits"][split] = {
            "n": n,
            "retrieval_must_contain": round(sum(r["retrieval_must"] for r in rows) / n, 4),
            "retrieval_exact": round(sum(r["retrieval_exact"] for r in rows) / n, 4),
            "echo_must_contain": round(sum(r["echo_must"] for r in rows) / n, 4),
            "echo_exact": round(sum(r["echo_exact"] for r in rows) / n, 4),
            "constant_best_id": best_c[1],
            "constant_best_answer": best_c[2],
            "constant_must_contain": round(best_c[0] / n, 4),
            "items": rows,
        }
        print(split, {k: out["splits"][split][k] for k in
                      ("n", "retrieval_must_contain", "retrieval_exact", "echo_must_contain",
                       "constant_must_contain")}, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
