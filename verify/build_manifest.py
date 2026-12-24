# -*- coding: utf-8 -*-
"""Regenerate verify/release_manifest.json for the frozen release artifacts.

Run only when intentionally re-freezing the release; research PRs should add new
files instead of rewriting the frozen manifest.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "verify" / "release_manifest.json"

FILES = [
    "paper/DUMM-preprint-v1-20261224.pdf",
    "paper/DUMM-preprint-v1-20261224.md",
    "src/unified_token_field/field.py",
    "src/unified_token_field/field_model.py",
    "src/atoms/math_atoms.jsonl",
    "src/atoms/math_atoms_ext.jsonl",
    "src/atoms/math_atoms_ext2.jsonl",
    "src/atoms/math_atoms_ext3.jsonl",
    "src/atoms/language_atoms.jsonl",
    "src/atoms/multimodal_atoms.jsonl",
    "src/atoms/music_atoms.jsonl",
    "src/atoms/language_feed_v0/language_phonology_atoms.jsonl",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    items = []
    for rel in FILES:
        p = ROOT / rel
        if not p.is_file():
            raise SystemExit(f"missing release artifact: {rel}")
        items.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)})
    out = {
        "schema": "dumm-nsml-release-manifest-v1",
        "frozen": "2026-12-24",
        "doi": "10.5281/zenodo.25595729",
        "files": items,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST} ({len(items)} files)")


if __name__ == "__main__":
    main()
