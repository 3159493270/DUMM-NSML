# -*- coding: utf-8 -*-
"""Full atom-table structural audit for all 6 loaded files (235 rows). Shape/atomic flags only; not completeness."""
import json, pathlib, collections
HERE = pathlib.Path(__file__).resolve().parent
FILES = ["math_atoms.jsonl", "math_atoms_ext.jsonl", "math_atoms_ext2.jsonl", "math_atoms_ext3.jsonl",
         "language_atoms.jsonl", "multimodal_atoms.jsonl", "music_atoms.jsonl",
         "language_feed_v0/language_phonology_atoms.jsonl"]
allowed_kinds = {
    "math": {"symbol", "operator", "law", "rule", "theorem", "equation", "definition", "axiom"},
    "language": {"grapheme", "rule", "phoneme"},
    "multimodal": {"primitive"},
    "music": {"primitive", "rule"},
}
statuses = {"seed", "needs_review", "frontier_candidate", "candidate"}
errors = []
ids = set()
by_file = {}
by_status = collections.Counter()
for fn in FILES:
    p = HERE / fn
    rows = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line); rows.append(r)
        for field in ("id", "domain", "modality", "kind", "name", "statement", "atomic", "can_split_into", "status", "source"):
            if field not in r:
                errors.append(f"{fn}:{n}: missing {field}")
        if r.get("id") in ids:
            errors.append(f"{fn}:{n}: duplicate id {r.get('id')}")
        ids.add(r.get("id"))
        if r.get("atomic") is not True:
            errors.append(f"{fn}:{n}: atomic != true")
        if r.get("can_split_into") not in ([], None):
            errors.append(f"{fn}:{n}: can_split_into nonempty")
        dom = ("multimodal" if fn.startswith("multimodal") else
               "language" if fn.startswith("language") else
               "music" if fn.startswith("music") else "math")
        if r.get("domain") != dom:
            errors.append(f"{fn}:{n}: domain mismatch {r.get('domain')} != {dom}")
        if r.get("kind") not in allowed_kinds.get(dom, set()):
            errors.append(f"{fn}:{n}: bad kind {r.get('kind')} for {dom}")
        if r.get("status") not in statuses:
            errors.append(f"{fn}:{n}: bad status {r.get('status')}")
        by_status[str(r.get("status"))] += 1
    by_file[fn] = len(rows)
res = {
    "date": "2026-12-24",
    "files": by_file,
    "total": sum(by_file.values()),
    "by_status": dict(by_status),
    "errors": errors,
    "passed": not errors,
    "note": "Structural/atomic-flag audit only. It does not prove mathematical completeness, source correctness, or frontier coverage; all source rows remain pending.",
}
(HERE / "validation_full_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
