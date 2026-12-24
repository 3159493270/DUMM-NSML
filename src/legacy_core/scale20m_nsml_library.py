# -*- coding: utf-8 -*-
"""Extract prototype NSML page library to separate per-seed physical files.
Stores full 8000x8 nsml_pages + nsml_count (append-only buffer, not full NSML);
verifies reload exact, count, inactive slots remain -1. No training. No release."""
import hashlib, json, os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20263401, 20263402, 20263403]
OUT = os.path.join(HERE, "scale20m_nsml_library_results.json")
rows = []
for seed in SEEDS:
    src = os.path.join(HERE, f"scale20m_qfix_nsml_seed{seed}.pt")
    if not os.path.exists(src):
        rows.append({"seed": seed, "missing": True}); continue
    ck = torch.load(src, map_location="cpu")
    sd = ck["state_dict"]
    pages = sd["nsml_pages"].detach().cpu().numpy().astype(np.int64)
    count = int(sd["nsml_count"].item())
    dst = os.path.join(HERE, f"scale20m_nsml_library_seed{seed}.npz")
    np.savez_compressed(dst, pages=pages, count=np.array([count], dtype=np.int64))
    z = np.load(dst)
    same = bool(np.array_equal(z["pages"], pages) and int(z["count"][0]) == count)
    inactive_ok = bool((pages[count:] == -1).all()) if count < pages.shape[0] else True
    sha = hashlib.sha256(pages.tobytes()).hexdigest()
    meta = {"seed": seed, "source_checkpoint": os.path.basename(src),
            "library_file": os.path.basename(dst), "shape": list(pages.shape),
            "count": count, "dtype": str(pages.dtype),
            "inactive_slots_minus_one": inactive_ok,
            "sha256_pages": sha, "reload_exact": same,
            "note": "prototype NSML page table only (8000x8, 4 key+4 value; not full NSML/own semantic library)"}
    mp = os.path.join(HERE, f"scale20m_nsml_library_seed{seed}_meta.json")
    open(mp, "w", encoding="utf-8").write(json.dumps(meta, ensure_ascii=False, indent=1))
    row = {"seed": seed, "library_file": os.path.basename(dst), "bytes": os.path.getsize(dst),
           "count": count, "shape": list(pages.shape), "reload_exact": same,
           "inactive_ok": inactive_ok, "sha256": sha}
    rows.append(row); print("LIB", row, flush=True)
res = {"note": "Prototype NSML page-table external library extraction; append-only 8000x8, count; not full NSML/own semantic library/assembly; no release",
       "rows": rows, "run_ok": all(r.get("reload_exact") and r.get("inactive_ok") for r in rows)}
open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
