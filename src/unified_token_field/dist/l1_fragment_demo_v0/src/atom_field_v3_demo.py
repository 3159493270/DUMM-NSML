# -*- coding: utf-8 -*-
"""Unified field atom map v3: math 68 + language 30 + multimodal 20 + pinyin
phonology candidates 66 = 184 atom tokens in ONE flat field with 83 native tokens.
Candidates are NOT promoted to validated 相元 without review; toy only; no release."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, VOCAB_SIZE, MODALITIES, OFFSET
from field_model import FieldModel

ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
FILES = ["math_atoms.jsonl", "language_atoms.jsonl", "multimodal_atoms.jsonl",
         "language_feed_v0/language_phonology_atoms.jsonl"]


def load_atoms():
    out = []
    for fn in FILES:
        for line in open(os.path.join(ATOM_DIR, fn), encoding="utf-8"):
            if line.strip(): out.append(json.loads(line))
    return out


def main():
    torch.set_num_threads(2); torch.manual_seed(0)
    fld = UnifiedTokenField.load(os.path.join(HERE, "demo_field.json"))
    n_native = len(fld.tokens)
    atoms = load_atoms()
    for i, a in enumerate(atoms):
        fld.append("xiangyuan", f"{a['domain']}:{a['kind']}", i)
    fld.assert_unified()
    out = os.path.join(HERE, "atom_field_v3.json"); fld.save(out)
    fld2 = UnifiedTokenField.load(out)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok, mod = fld.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = model(tok, mod)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    domains = {}
    for a in atoms: domains[a["domain"]] = domains.get(a["domain"], 0) + 1
    res = {"prototype": "unified_token_field_v0 + atom table v3 (incl. phonology candidates)",
           "status": "protocol/field smoke only; NOT trained; NOT capability; phonology candidates needs_review",
           "single_field": True, "page_table": False, "nsml_pages": False,
           "vocab_size": VOCAB_SIZE, "native_tokens": n_native, "atom_tokens": len(atoms),
           "total_tokens": len(fld.tokens), "atom_domains": domains,
           "atom_offset": OFFSET["xiangyuan"], "atom_ids_ok": all(OFFSET["xiangyuan"] + i in set(fld.token_ids().tolist()) for i in range(len(atoms))),
           "reload_exact": reload_exact, "caption_tokens": 0,
           "model": {"params": model.param_count(), "d": 48,
                     "forward_ok": bool(torch.isfinite(logits).all()),
                     "random_loss": round(float(loss.item()), 5), "grads_finite": grads_ok},
           "note": "118 validated-seed atoms + 66 pinyin phonology candidates in one field; phonology candidates needs_review; no page table; no training; no release."}
    open(os.path.join(HERE, "atom_field_v3_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
