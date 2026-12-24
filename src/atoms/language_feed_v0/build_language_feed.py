# -*- coding: utf-8 -*-
"""Language feed v0: parse real CC-CEDICT + Gutenberg poetry/prose into feed
artifacts and grapheme/word CANDIDATES. Feed is not 相元; no atom table change
without review; no model training; no release."""
import gzip, hashlib, json, os, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TXT = ROOT / "教材"
CEDICT = TXT / "open_corpus" / "cedict_1_0_ts_utf-8_mdbg.txt"
POETRY = [TXT / "新书候选-20261222" / "诗经_中文.txt", TXT / "新书候选-20261222" / "唐诗三百首_中文.txt"]
PROSE = [TXT / "新书候选-20261222" / "红楼梦_中文.txt"]

CEDICT_RE = re.compile(r"^(\S+)\s+(\S+)\s+\[([^\]]+)\]\s+/(.*)/\s*$")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def sha(p):
    h = hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()


def gutenberg_body(text):
    m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", text, re.I)
    if m: text = text[m.end():]
    m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    if m: text = text[:m.start()]
    return text


def parse_cedict():
    entries = 0; chars = Counter(); words = Counter(); sample = []
    with gzip.open(HERE / "cedict_entries.jsonl.gz", "wt", encoding="utf-8", newline="\n") as gz:
        for line in CEDICT.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"): continue
            m = CEDICT_RE.match(line)
            if not m: continue
            trad, simp, pinyin, defs = m.groups()
            row = {"traditional": trad, "simplified": simp, "pinyin": pinyin,
                   "definitions": [d for d in defs.split("/") if d]}
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")
            entries += 1
            chars.update(c for c in trad + simp if CJK.match(c))
            words[simp] += 1
            if len(sample) < 5: sample.append(row)
    return {"entries": entries, "unique_headword_chars": len(chars), "unique_simplified": len(words),
            "char_counts": chars, "sample": sample}


def read_gutenberg(path):
    return gutenberg_body(path.read_text(encoding="utf-8", errors="ignore"))


def parse_poetry():
    lines = []; chars = Counter(); files = {}
    with open(HERE / "poetry_lines.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for p in POETRY:
            body = read_gutenberg(p); n_lines = 0; n_chars = 0
            for ln in body.splitlines():
                s = ln.strip()
                if not s: continue
                han = CJK.findall(s)
                if not han: continue
                # poetry lines in these files are short; keep lines <= 80 chars
                if len(s) > 80: continue
                row = {"source": p.name, "line": n_lines, "text": s, "chars": len(han)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                lines.append(row); chars.update(han); n_lines += 1; n_chars += len(han)
            files[p.name] = {"lines": n_lines, "chars": n_chars, "bytes": p.stat().st_size, "sha256": sha(p)}
    return {"lines": len(lines), "unique_chars": len(chars), "char_counts": chars, "files": files}


def parse_prose():
    lines = []; chars = Counter(); files = {}
    with gzip.open(HERE / "prose_lines.jsonl.gz", "wt", encoding="utf-8", newline="\n") as gz:
        for p in PROSE:
            body = read_gutenberg(p); n_lines = 0; n_chars = 0
            for ln in body.splitlines():
                s = ln.strip()
                if not s: continue
                han = CJK.findall(s)
                if not han: continue
                gz.write(json.dumps({"source": p.name, "text": s}, ensure_ascii=False) + "\n")
                n_lines += 1; n_chars += len(han); chars.update(han)
            files[p.name] = {"lines": n_lines, "chars": n_chars, "bytes": p.stat().st_size, "sha256": sha(p)}
    return {"lines": n_lines, "unique_chars": len(chars), "char_counts": chars, "files": files}


def write_candidates(all_chars, atom_existing):
    # candidates only; do not merge into validated language_atoms.jsonl without review
    rows = []
    for ch, n in all_chars.most_common():
        if ch in atom_existing: continue
        rows.append({"unit": ch, "kind": "grapheme_candidate", "frequency": int(n),
                     "atomic_claim": "needs_review", "note": "candidate from dictionary/poetry/prose feed; not yet a validated 相元"})
        if len(rows) >= 3000: break
    with open(HERE / "language_unit_candidates.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main():
    t0 = time.time()
    existing = set()
    atom_path = HERE.parent / "language_atoms.jsonl"
    if atom_path.exists():
        for line in atom_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                a = json.loads(line)
                if a.get("kind") == "grapheme": existing.add(a.get("name", ""))
    ced = parse_cedict()
    poe = parse_poetry()
    pro = parse_prose()
    all_chars = Counter()
    for d in (ced, poe, pro):
        all_chars.update(d["char_counts"])
    # char inventory (counts; no definition claims)
    inv = [{"char": ch, "count": int(n)} for ch, n in all_chars.most_common()]
    (HERE / "char_inventory.json").write_text(json.dumps({"unique": len(inv), "items": inv}, ensure_ascii=False, indent=1), encoding="utf-8")
    n_cand = write_candidates(all_chars, existing)
    manifest = {
        "feed": "language_feed_v0", "date": "2026-12-23",
        "status": "feed/candidate extraction only; not 相元 validated; no model training; no release",
        "sources": {
            "cedict": {"path": str(CEDICT), "bytes": CEDICT.stat().st_size, "sha256": sha(CEDICT),
                       "license_note": "CC-CEDICT (MDBG); check redistribution terms before release"},
            "poetry": poe["files"], "prose": pro["files"],
            "gutenberg_note": "Project Gutenberg public-domain texts; headers/license stripped before line extraction",
        },
        "counts": {"cedict_entries": ced["entries"],
                   "cedict_unique_headword_chars": ced["unique_headword_chars"],
                   "poetry_lines": poe["lines"], "poetry_unique_chars": poe["unique_chars"],
                   "prose_lines": pro["lines"], "prose_unique_chars": pro["unique_chars"],
                   "all_unique_chars": len(all_chars),
                   "language_atom_seed_existing_graphemes": len(existing),
                   "new_grapheme_candidates": n_cand},
        "artifacts": ["cedict_entries.jsonl.gz", "poetry_lines.jsonl", "prose_lines.jsonl.gz",
                      "char_inventory.json", "language_unit_candidates.jsonl", "language_feed_results.json"],
        "note": "Dictionary entries, poetry lines, and prose lines are FEED materials. Grapheme candidates need review; they are NOT automatically 相元. Prose/poetry themselves are not 相元.",
    }
    (HERE / "feed_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "language_feed_results.json").write_text(json.dumps({
        "manifest": manifest["counts"], "elapsed_s": round(time.time() - t0, 1),
        "status": manifest["status"], "note": manifest["note"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"counts": manifest["counts"], "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
