# -*- coding: utf-8 -*-
"""Gate 1: integrity + minimal reproducible structural smoke.

Usage:
    python verify/run_gate.py
    python verify/run_gate.py --output gate_report.json

It does NOT train, does NOT evaluate raw skills, and does NOT measure phase atoms.
Research membership requires Gate 2 (see JOIN_TEAM.md).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]

ATOM_FILES = [
    ("math", "math_atoms.jsonl"),
    ("math", "math_atoms_ext.jsonl"),
    ("math", "math_atoms_ext2.jsonl"),
    ("math", "math_atoms_ext3.jsonl"),
    ("language", "language_atoms.jsonl"),
    ("multimodal", "multimodal_atoms.jsonl"),
    ("music", "music_atoms.jsonl"),
    ("language", "language_feed_v0/language_phonology_atoms.jsonl"),
]
ALLOWED_KINDS = {
    "math": {"symbol", "operator", "law", "rule", "theorem", "equation", "definition", "axiom"},
    "language": {"grapheme", "rule", "phoneme"},
    "multimodal": {"primitive"},
    "music": {"primitive", "rule"},
}
STATUSES = {"seed", "needs_review", "frontier_candidate", "candidate"}


class Checks:
    def __init__(self):
        self.results = []

    def add(self, name, fn):
        try:
            detail = fn()
            self.results.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # noqa: BLE001
            self.results.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

    def passed(self):
        return all(r["passed"] for r in self.results)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_expected():
    return json.loads((ROOT / "verify" / "expected.json").read_text(encoding="utf-8"))


def check_required(expected):
    missing = [p for p in expected["required_files"] if not (ROOT / p).is_file()]
    if missing:
        raise AssertionError("missing required files: " + ", ".join(missing))
    present_forbidden = [p for p in expected["forbidden_files"] if (ROOT / p).exists()]
    if present_forbidden:
        raise AssertionError("answer-key files must not be in the public repo: " + ", ".join(present_forbidden))
    return f"{len(expected['required_files'])} required files present; {len(expected['forbidden_files'])} forbidden absent"


def check_integrity():
    manifest = json.loads((ROOT / "verify" / "release_manifest.json").read_text(encoding="utf-8"))
    bad = []
    for item in manifest["files"]:
        p = ROOT / item["path"]
        if not p.is_file():
            bad.append(f"missing {item['path']}")
            continue
        if sha256(p) != item["sha256"]:
            bad.append(f"hash mismatch {item['path']}")
    if bad:
        raise AssertionError("; ".join(bad))
    return f"{len(manifest['files'])} frozen artifacts match SHA-256"


def check_paper(expected):
    md = (ROOT / "paper" / "DUMM-preprint-v1-20261224.md").read_text(encoding="utf-8")
    if expected["paper_marker"] not in md:
        raise AssertionError("paper marker missing in Markdown")
    pdf = ROOT / "paper" / "DUMM-preprint-v1-20261224.pdf"
    if pdf.stat().st_size < expected["paper_min_bytes"]:
        raise AssertionError("PDF too small")
    with pdf.open("rb") as f:
        if f.read(5) != b"%PDF-":
            raise AssertionError("PDF header invalid")
    for rel in ("README.md", "CITATION.cff", "paper/PUBLICATION_NOTE.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        if expected["doi"] not in text:
            raise AssertionError(f"DOI missing in {rel}")
    return f"PDF bytes={pdf.stat().st_size}; DOI={expected['doi']}; marker present"


def check_atoms(expected):
    ids = set()
    errors = []
    total = 0
    by_status = {}
    by_file = {}
    for dom, rel in ATOM_FILES:
        p = ROOT / "src" / "atoms" / rel
        rows = 0
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rows += 1
            r = json.loads(line)
            for field in ("id", "domain", "modality", "kind", "name", "statement", "atomic", "can_split_into", "status", "source"):
                if field not in r:
                    errors.append(f"{rel}:{n}: missing {field}")
            rid = r.get("id")
            if rid in ids:
                errors.append(f"{rel}:{n}: duplicate id {rid}")
            ids.add(rid)
            if r.get("atomic") is not True:
                errors.append(f"{rel}:{n}: atomic != true")
            if r.get("can_split_into") not in ([], None):
                errors.append(f"{rel}:{n}: can_split_into nonempty")
            if r.get("domain") != dom:
                errors.append(f"{rel}:{n}: domain mismatch")
            if r.get("kind") not in ALLOWED_KINDS.get(dom, set()):
                errors.append(f"{rel}:{n}: bad kind")
            if r.get("status") not in STATUSES:
                errors.append(f"{rel}:{n}: bad status")
            st = str(r.get("status"))
            by_status[st] = by_status.get(st, 0) + 1
        by_file[rel] = rows
        total += rows
    if errors:
        raise AssertionError("; ".join(errors[:10]))
    if total != expected["atom_total"]:
        raise AssertionError(f"atom total {total} != expected {expected['atom_total']}")
    if by_status != expected["atom_status"]:
        raise AssertionError(f"atom status counts {by_status} != expected {expected['atom_status']}")
    return {
        "total": total,
        "by_status": by_status,
        "files": by_file,
        "boundary": "structural/atomic-flag audit only; does not prove source correctness or completeness",
    }


def _import_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_field_smoke(expected):
    import torch

    field_mod = _import_from(ROOT / "src" / "unified_token_field" / "field.py", "dumm_field")
    model_mod = _import_from(ROOT / "src" / "unified_token_field" / "field_model.py", "dumm_field_model")
    if list(field_mod.MODALITIES) != expected["field_modalities"]:
        raise AssertionError("modality list mismatch")
    if field_mod.VOCAB_SIZE != expected["field_vocab_size"] or field_mod.STRIDE != expected["field_stride"]:
        raise AssertionError("vocab/stride mismatch")

    field = field_mod.UnifiedTokenField()
    for i, modality in enumerate(field_mod.MODALITIES):
        field.append(modality, "gate-smoke", i + 1)
    field.assert_unified()
    if len(field.tokens) != len(field_mod.MODALITIES):
        raise AssertionError("token count mismatch")
    if not (field.summary()["single_field"] and not field.summary()["page_table"]):
        raise AssertionError("not a single-field state")

    torch.manual_seed(0)
    model = model_mod.FieldModel(vocab_size=field_mod.VOCAB_SIZE, num_modalities=len(field_mod.MODALITIES))
    tok_ids, mod_ids = field.to_tensors()
    with torch.no_grad():
        out = model(tok_ids, mod_ids)
    if tuple(out.shape) != (1, len(field.tokens), field_mod.VOCAB_SIZE):
        raise AssertionError(f"unexpected forward shape {tuple(out.shape)}")

    with tempfile.TemporaryDirectory(prefix="dumm-gate-") as td:
        p = Path(td) / "field_state.json"
        field.save(str(p))
        loaded = field_mod.UnifiedTokenField.load(str(p))
        loaded.assert_unified()
        if len(loaded.tokens) != len(field.tokens):
            raise AssertionError("save/load token count mismatch")

    return {
        "tokens": len(field.tokens),
        "vocab_size": field_mod.VOCAB_SIZE,
        "forward_shape": list(out.shape),
        "save_load": "ok",
        "note": "structural smoke only; no capability claim",
    }


def check_compile():
    files = sorted((ROOT / "src").rglob("*.py"))
    errors = []
    for p in files:
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as exc:
            errors.append(f"{p.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
    if errors:
        raise AssertionError("; ".join(errors[:10]))
    return f"{len(files)} Python files parse"


def check_required_six():
    names = [
        "image_interaction_field_v1.py",
        "music_interaction_field_v1.py",
        "math_interaction_field_v1.py",
        "language_interaction_field_v1.py",
        "video_interaction_field_v1.py",
        "programming_interaction_field_v1.py",
    ]
    missing = [n for n in names if not (ROOT / "src" / "unified_token_field" / n).is_file()]
    if missing:
        raise AssertionError("missing six-field scripts: " + ", ".join(missing))
    return "six field scripts present"


def git_commit():
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        return out
    except Exception:
        return "uncommitted"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "gate_report.json"))
    args = ap.parse_args()

    expected = load_expected()
    checks = Checks()
    checks.add("required files / anti-leak", lambda: check_required(expected))
    checks.add("frozen artifact hashes", check_integrity)
    checks.add("paper and DOI", lambda: check_paper(expected))
    checks.add("candidate atom table structure", lambda: check_atoms(expected))
    checks.add("unified token field smoke", lambda: check_field_smoke(expected))
    checks.add("six rule-field scripts", check_required_six)
    checks.add("Python syntax", check_compile)

    report = {
        "schema": "dumm-nsml-gate-report-v1",
        "gate": "Gate 1 (reproducible integrity + structural smoke)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "commit": git_commit(),
        "python": sys.version.split()[0],
        "passed": checks.passed(),
        "checks": checks.results,
        "research_gate": "Gate 2 is separate; see JOIN_TEAM.md",
        "note": "Does not train or grade phase atoms; no capability claim.",
    }
    out = Path(args.output)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in checks.results:
        status = "PASS" if item["passed"] else "FAIL"
        print(f"[{status}] {item['name']}: {item['detail']}")
    print("GATE1", "PASS" if report["passed"] else "FAIL", "->", out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
