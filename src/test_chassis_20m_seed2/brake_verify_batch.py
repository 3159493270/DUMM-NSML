# -*- coding: utf-8 -*-
"""Batch NSML cross-check brake prototype (test chassis seed2):
normal local==NSML-latest vs corrupt local==NSML-latest over 64 key queries.
Not truth verifier (if NSML wrong it fails); not factory; no release."""
import json, os, sys, torch
import numpy as np
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__)); DEV = dml.device()
N.D = 1280; torch.set_num_threads(6)
cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(DEV); model.eval()
z = np.load(os.path.join(HERE, "nsml_library_seed20263402.npz"))
model.nsml_pages.copy_(torch.from_numpy(z["pages"].astype(np.int64)).to(DEV))
model.nsml_count[0] = int(z["count"][0])
count = int(model.nsml_count.item())
pages = model.nsml_pages[:count]
flat_keys = pages[:, 0::2].reshape(-1).detach().cpu().tolist()
flat_vals = pages[:, 1::2].reshape(-1).detach().cpu().tolist()
qkeys = sorted(set(pages[600:650, 0::2].reshape(-1).detach().cpu().tolist()))[:64]
norm_ok = corrupt_ok = 0; rows = []
for i, key in enumerate(qkeys):
    latest = max(j for j, k in enumerate(flat_keys) if k == key)
    v = flat_vals[latest]
    ep = tr.build_unified(cards, 9400 + i, "A", 20263401, modality=0, cls=1)
    wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
    ids[wp[0] - 2] = key; ids[wp[0]] = v
    ep["key_targets"][0] = key; ep["value_targets"][0] = v - tr.MEMORY_LO
    qpos = ep["mem_query_pos"]; ids[qpos] = key; tgt[qpos] = v
    ep = {k: (x.to(DEV) if torch.is_tensor(x) else x) for k, x in ep.items()}
    with torch.no_grad():
        local = int(model.run(ep, "full")["mem_logits"].argmax(-1).item())
        corrupt = int(model.run(ep, "corrupt")["mem_logits"].argmax(-1).item())
        read = int(model.archive_logits(model.nsml_pages[latest // 4].unsqueeze(0),
                                        torch.tensor([latest % 4], device=DEV)).argmax(-1).item())
    norm_ok += int(local == read == v)
    corrupt_ok += int(corrupt == read == v)
    rows.append({"key": key, "target": v, "local": local, "corrupt": corrupt, "nsml_read": read,
                 "normal_pass": bool(local == read == v), "corrupt_pass": bool(corrupt == read == v)})
res = {"chassis": "test_chassis_20m_seed2", "n": len(rows),
       "normal_pass": norm_ok, "corrupt_pass": corrupt_ok,
       "normal_pass_rate": round(norm_ok / len(rows), 4),
       "corrupt_pass_rate": round(corrupt_ok / len(rows), 4),
       "note": "batch NSML cross-check brake prototype; NSML assumed correct; not truth/factory; no release",
       "rows": rows}
open(os.path.join(HERE, "brake_verify_batch_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False), flush=True)
