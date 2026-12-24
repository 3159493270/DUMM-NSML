# -*- coding: utf-8 -*-
"""Unified field atom map v4: add 30 math extension candidates (number theory,
linear algebra, abstract algebra, probability, analysis, logic, topology).
Total 214 atom tokens in one flat field. Candidates needs_review; toy only; no release."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, VOCAB_SIZE, MODALITIES, OFFSET
from field_model import FieldModel

ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
FILES = ["math_atoms.jsonl", "math_atoms_ext.jsonl", "language_atoms.jsonl",
         "multimodal_atoms.jsonl", "language_feed_v0/language_phonology_atoms.jsonl"]


def main():
    torch.set_num_threads(2); torch.manual_seed(0)
    atoms = []
    for fn in FILES:
        for line in open(os.path.join(ATOM_DIR, fn), encoding="utf-8"):
            if line.strip(): atoms.append(json.loads(line))
    # basic strict checks on all rows
    ids = [a["id"] for a in atoms]
    assert len(ids) == len(set(ids)), "duplicate atom ids"
    assert all(a.get("atomic") is True and a.get("can_split_into") == [] for a in atoms)
    fld = UnifiedTokenField.load(os.path.join(HERE, "demo_field.json"))
    n_native = len(fld.tokens)
    for i, a in enumerate(atoms):
        fld.append("xiangyuan", f"{a['domain']}:{a['kind']}", i)
    fld.assert_unified()
    out = os.path.join(HERE, "atom_field_v4.json"); fld.save(out)
    fld2 = UnifiedTokenField.load(out)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok, mod = fld.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = model(tok, mod)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    dom = {}
    for a in atoms: dom[a["domain"]] = dom.get(a["domain"], 0) + 1
    res = {"prototype": "unified_token_field_v0 + atom map v4 (math extension + phonology candidates)",
           "status": "protocol/field smoke only; NOT trained; NOT capability; math_ext/phonology needs_review",
           "single_field": True, "page_table": False, "nsml_pages": False,
           "vocab_size": VOCAB_SIZE, "native_tokens": n_native, "atom_tokens": len(atoms),
           "total_tokens": len(fld.tokens), "atom_domains": dom,
           "atom_offset": OFFSET["xiangyuan"],
           "atom_ids_ok": all(OFFSET["xiangyuan"] + i in set(fld.token_ids().tolist()) for i in range(len(atoms))),
           "reload_exact": reload_exact, "caption_tokens": 0,
           "model": {"params": model.param_count(), "d": 48,
                     "forward_ok": bool(torch.isfinite(logits).all()),
                     "random_loss": round(float(loss.item()), 5), "grads_finite": grads_ok},
           "note": "214 atoms (math 98 incl. 30 extension candidates; language 96 incl. 66 phonology candidates; multimodal 20) + 83 native tokens in one field; candidates needs_review; no page table; no training; no release."}
    open(os.path.join(HERE, "atom_field_v4_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
