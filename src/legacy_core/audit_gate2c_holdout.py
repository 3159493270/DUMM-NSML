# -*- coding: utf-8 -*-
"""audit_gate2c_holdout.py: strict audit for a Gate2c new-holdout v2 file.
Checks: schema, a==KB answer, must_contain in a and not in q, source_kb_id,
exact/near duplicate against spent/training questions, internal duplicates.
Does NOT generate questions and does NOT touch the holdout.
"""
import argparse, hashlib, json, os, re, difflib

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def norm(s):
    return re.sub(r"\s+", "", str(s)).lower()


def bigrams(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}


def jac(a, b):
    A, B = bigrams(a), bigrams(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def add_q(out, q, label, seen):
    if isinstance(q, str) and q.strip():
        key = norm(q)
        if key not in seen:
            seen.add(key)
            out.append({"q": q, "label": label})


def extract(obj, label, out, seen, depth=0):
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k in ("q", "prompt", "question", "query"):
            if isinstance(obj.get(k), str):
                add_q(out, obj[k], label, seen)
        for k, v in obj.items():
            if k in ("q", "prompt", "question", "query"):
                continue
            if isinstance(v, (dict, list)):
                extract(v, label, out, seen, depth + 1)
    elif isinstance(obj, list):
        for x in obj:
            if isinstance(x, str):
                add_q(out, x, label, seen)
            else:
                extract(x, label, out, seen, depth + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-items", type=int, default=24)
    args = ap.parse_args()

    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]
    kb_by_id = {x["id"]: x for x in kb}
    raw = open(args.holdout, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    d = json.loads(raw.decode("utf-8"))
    items = d.get("items", d.get("questions", []))
    errors = []
    if not isinstance(items, list) or not items:
        errors.append("no items list")
        items = []

    # spent/training questions: manifest branches, files, and the KB training prompts
    spent = []
    seen = set()
    for key in ("train_queries", "P17", "R15", "clean32", "fam_clean"):
        if key in man:
            extract(man[key], "manifest:" + key, spent, seen)
    for name in ("loop_fresh24.json", "loop_fresh25.json", "new_holdout_v1.json"):
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            extract(json.load(open(p, encoding="utf-8")), name, spent, seen)
    for rel in ("教材/qa_probe.json", "教材/qa_留出.json", "教材/qa_留出_v2.json", "教材/qa_短答训练.json"):
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            extract(json.load(open(p, encoding="utf-8")), rel, spent, seen)

    ids = set(); idx = []; exact_dups = []; near = []; internal_near = []
    valid = []
    for i, x in enumerate(items):
        if not isinstance(x, dict):
            errors.append(f"item {i} not dict"); continue
        for k in ("id", "q", "a", "must_contain", "source_kb_id"):
            if k not in x:
                errors.append(f"item {i} missing {k}")
        q = str(x.get("q", "")); a = str(x.get("a", "")); sid = x.get("source_kb_id")
        iid = str(x.get("id", ""))
        if iid in ids:
            errors.append(f"duplicate id {iid}")
        ids.add(iid)
        if not q.strip():
            errors.append(f"{iid}: empty q")
        if sid not in kb_by_id:
            errors.append(f"{iid}: unknown source_kb_id {sid}")
        else:
            if a != kb_by_id[sid]["a"]:
                errors.append(f"{iid}: a != KB answer for {sid}")
        mc = x.get("must_contain")
        if not isinstance(mc, list) or not mc:
            errors.append(f"{iid}: must_contain not nonempty list")
        else:
            for m in mc:
                if not isinstance(m, str) or not m:
                    errors.append(f"{iid}: empty/non-str must_contain")
                elif m not in a:
                    errors.append(f"{iid}: must_contain {m!r} not in a")
                elif m in q:
                    errors.append(f"{iid}: must_contain {m!r} echoed in q")
        idx.append({"id": iid, "q": q, "a": a, "must_contain": mc, "source_kb_id": sid})
        valid.append((iid, q))
        if norm(q) in seen:
            exact_dups.append([iid, q])

    # near duplicates against spent + internal
    for iid, q in valid:
        best = (0.0, "", "")
        for s in spent:
            v = jac(q, s["q"])
            if v > best[0]:
                best = (v, s["label"], s["q"])
        if best[0] >= 0.70:
            near.append([iid, q, round(best[0], 3), best[1], best[2]])
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            v = jac(valid[i][1], valid[j][1])
            if v >= 0.70:
                internal_near.append([valid[i][0], valid[j][0], round(v, 3)])

    sources = [x.get("source_kb_id") for x in items if isinstance(x, dict)]
    uncovered = [k["id"] for k in kb if k["id"] not in set(sources)]
    if len(items) < args.min_items:
        errors.append(f"n_items {len(items)} < min_items {args.min_items}")
    audit = {
        "n_items": len(items),
        "distinct_sources": len(set(sources)),
        "uncovered_sources": uncovered,
        "errors": errors,
        "exact_dups": exact_dups,
        "near_dups_ge_0.70": near,
        "internal_near_dups": internal_near,
        "sha256": sha,
        "provenance": {k: d.get(k) for k in ("version", "created", "mark", "note", "author", "generator") if k in d},
        "schema_ok": not errors,
    }
    open(args.out, "w", encoding="utf-8").write(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({k: audit[k] for k in ("n_items", "distinct_sources", "uncovered_sources", "errors", "exact_dups", "near_dups_ge_0.70", "internal_near_dups", "sha256", "schema_ok")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
