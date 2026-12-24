# -*- coding: utf-8 -*-
"""Test-chassis simple interaction: key/value command -> model write -> local read
-> NSML latest cross-check. Not natural-language/true interaction/factory."""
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

key, val = 81, 455  # test command: write 81 -> 455
ep = tr.build_unified(cards, 9200, "A", 20263401, modality=0, cls=1)
wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
ids[wp[0] - 2] = key; ids[wp[0]] = val
ep["key_targets"][0] = key; ep["value_targets"][0] = val - tr.MEMORY_LO
qpos = ep["mem_query_pos"]; ids[qpos] = key; tgt[qpos] = val
ep = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in ep.items()}
before = int(model.nsml_count.item())
with torch.no_grad():
    o = model.run(ep, "full", write_nsml=True)
    local_pred = int(o["mem_logits"].argmax(-1).item())
    after = int(model.nsml_count.item())
    pages_cpu = model.nsml_pages[:after].detach().cpu()
    flat_keys = pages_cpu[:, 0::2].reshape(-1).tolist(); flat_vals = pages_cpu[:, 1::2].reshape(-1).tolist()
    latests = [i for i, k in enumerate(flat_keys) if k == key]
    latest = max(latests) if latests else None
    nsml_val = flat_vals[latest] if latest is not None else None
    nsml_read = None
    if latest is not None:
        nsml_read = int(model.archive_logits(model.nsml_pages[latest // 4].unsqueeze(0),
                                             torch.tensor([latest % 4], device=DEV)).argmax(-1).item())
res = {"chassis": "test_chassis_20m_seed2", "command": {"key": key, "value": val},
       "count": [before, after], "local_pred": local_pred, "nsml_latest_value": nsml_val,
       "nsml_read": nsml_read, "pass": bool(local_pred == val == nsml_val == nsml_read),
       "note": "key/value command interaction at model token level; NOT natural language/true interaction/factory; no release"}
open(os.path.join(HERE, "interact_test_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
