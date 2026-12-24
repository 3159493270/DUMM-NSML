# -*- coding: utf-8 -*-
"""Validate 相元 atomic seed tables: every row must be one atom and not decomposable."""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
FILES = ["math_atoms.jsonl", "language_atoms.jsonl", "multimodal_atoms.jsonl"]
allowed_kinds = {"math": {"symbol", "operator", "law", "rule"},
                 "language": {"grapheme", "rule"},
                 "multimodal": {"primitive"}}
statuses = {"seed", "needs_review", "frontier_candidate", "candidate"}
errors = []; rows_by = {}; ids = set()
for fn in FILES:
    rows = []
    for n, line in enumerate((HERE / fn).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip(): continue
        r = json.loads(line); rows.append(r)
        for field in ("id", "domain", "modality", "kind", "name", "statement", "atomic", "can_split_into", "status", "source"):
            if field not in r: errors.append(f"{fn}:{n}: missing {field}")
        if r.get("id") in ids: errors.append(f"{fn}:{n}: duplicate id {r.get('id')}")
        ids.add(r.get("id"))
        if r.get("atomic") is not True: errors.append(f"{fn}:{n}: atomic != true")
        if r.get("can_split_into") not in ([], None): errors.append(f"{fn}:{n}: can_split_into nonempty")
        if r.get("kind") not in allowed_kinds.get(r.get("domain"), set()):
            errors.append(f"{fn}:{n}: bad kind {r.get('kind')}")
        if r.get("status") not in statuses: errors.append(f"{fn}:{n}: bad status {r.get('status')}")
        if r.get("domain") != ("multimodal" if fn.startswith("multimodal") else ("language" if fn.startswith("language") else "math")):
            errors.append(f"{fn}:{n}: domain mismatch")
    rows_by[fn] = len(rows)
res = {"files": rows_by, "total": sum(rows_by.values()), "errors": errors,
       "passed": not errors,
       "note": "This validates atomic-table shape and strict atomic flags; it does NOT prove mathematical completeness, source correctness, or frontier coverage. Coverage is tracked separately in coverage_math.json."}
(HERE / "validation_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False))
sys.exit(0 if res["passed"] else 1)
