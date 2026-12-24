# -*- coding: utf-8 -*-
"""Test-chassis key/value interaction + persistent library: write 81=2, 81=3,
read 81; save library; fresh body+library reload; read 81=3. Not NL chat/factory."""
import json, os, sys, torch
import numpy as np
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec
import interact_bridge as ib

HERE = os.path.dirname(os.path.abspath(__file__)); DEV = dml.device()
steps = [ib.respond("写 81 2"), ib.respond("读 81"), ib.respond("写 81 3"), ib.respond("读 81")]
newlib = os.path.join(HERE, "nsml_library_seed20263402_bridge.npz")
pages = ib.model.nsml_pages.detach().cpu().numpy().astype(np.int64)
count = int(ib.model.nsml_count.item())
np.savez_compressed(newlib, pages=pages, count=np.array([count], dtype=np.int64))
# fresh body + new library
m2 = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(DEV); m2.eval()
z = np.load(newlib)
m2.nsml_pages.copy_(torch.from_numpy(z["pages"].astype(np.int64)).to(DEV))
m2.nsml_count[0] = int(z["count"][0])
c = int(m2.nsml_count.item())
with torch.no_grad():
    flat_keys = m2.nsml_pages[:c, 0::2].reshape(-1).detach().cpu().tolist()
    flat_vals = m2.nsml_pages[:c, 1::2].reshape(-1).detach().cpu().tolist()
    idxs = [i for i, k in enumerate(flat_keys) if k == 81]
    j = max(idxs)
    read = int(m2.archive_logits(m2.nsml_pages[j // 4].unsqueeze(0),
                                 torch.tensor([j % 4], device=DEV)).argmax(-1).item()) - tr.MEMORY_LO
res = {"chassis": "test_chassis_20m_seed2", "steps": steps, "library_file": os.path.basename(newlib),
       "count": c, "reload_read_81": read, "pass": bool(read == 3),
       "note": "key/value command + persistent library reload; NOT NL/true interaction/factory; no release"}
open(os.path.join(HERE, "interact_persist_test_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
