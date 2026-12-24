# -*- coding: utf-8 -*-
"""Map the 118 atomic 相元 rows into ONE unified token field, together with the 83
native tokens from demo_field.json. Each 相元 row gets exactly one token (atomic);
no decomposition; no page table. Smoke only, no training/capability."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, VOCAB_SIZE, MODALITIES, OFFSET
from field_model import FieldModel

ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
ATOM_FILES = ["math_atoms.jsonl", "language_atoms.jsonl", "multimodal_atoms.jsonl"]


def load_atoms():
    out = []
    for fn in ATOM_FILES:
        for line in open(os.path.join(ATOM_DIR, fn), encoding="utf-8"):
            if line.strip():
                out.append(json.loads(line))
    return out


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    fld = UnifiedTokenField.load(os.path.join(HERE, "demo_field.json"))
    n_native = len(fld.tokens)
    atoms = load_atoms()
    for i, a in enumerate(atoms):
        fld.append("xiangyuan", f"{a['domain']}:{a['kind']}", i)
    fld.assert_unified()
    atom_offset = OFFSET["xiangyuan"]
    atom_ids_ok = all(atom_offset + i in set(fld.token_ids().tolist()) for i in range(len(atoms)))
    out_path = os.path.join(HERE, "atom_field.json")
    fld.save(out_path)
    fld2 = UnifiedTokenField.load(out_path)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok, mod = fld.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = model(tok, mod)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    domains = {}
    for a in atoms:
        domains[a["domain"]] = domains.get(a["domain"], 0) + 1
    res = {
        "prototype": "unified_token_field_v0 + 相元原子表_v2",
        "status": "protocol/smoke only; NOT trained; NOT capability",
        "single_field": True, "page_table": False, "nsml_pages": False,
        "vocab_size": VOCAB_SIZE,
        "native_tokens": n_native, "atom_tokens": len(atoms),
        "total_tokens": len(fld.tokens),
        "atom_domains": domains,
        "atom_offset": atom_offset, "atom_ids_ok": atom_ids_ok,
        "summary": fld.summary(), "reload_exact": reload_exact,
        "caption_tokens": 0,
        "model": {"name": "FieldModel(1-layer GRU, shared token embedding + modality embedding)",
                  "params": model.param_count(), "d": 48,
                  "forward_ok": bool(torch.isfinite(logits).all()),
                  "random_loss": float(loss.item()), "backward_grads_finite": grads_ok},
        "note": "Each atomic 相元 row is one token in the same flat field as raw text/math/image/graphic/audio/video tokens; no 8-token page; no training; no release."
    }
    open(os.path.join(HERE, "atom_field_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "summary"}, ensure_ascii=False))
    if not (atom_ids_ok and reload_exact and grads_ok and res["model"]["forward_ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
