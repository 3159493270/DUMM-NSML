# -*- coding: utf-8 -*-
"""Prototype NSML cross-check brake: local model answer vs NSML latest value.
Not a truth verifier; if NSML itself is wrong, this brake cannot know. Test only."""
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
pages_cpu = model.nsml_pages[:count].detach().cpu()
# use a key/value that is actually in the library; key's global latest value is target
key = int(pages_cpu[count - 1, 0]); val = int(pages_cpu[count - 1, 1])
flat_keys = pages_cpu[:, 0::2].reshape(-1).tolist(); flat_vals = pages_cpu[:, 1::2].reshape(-1).tolist()
latest = max(i for i, k in enumerate(flat_keys) if k == key)
nsml_val = flat_vals[latest]
# synthetic episode with slot0 = key/val; query same key
ep = tr.build_unified(cards, 9100, "A", 20263401, modality=0, cls=1)
wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
ids[wp[0] - 2] = key; ids[wp[0]] = nsml_val
ep["key_targets"][0] = key; ep["value_targets"][0] = nsml_val - tr.MEMORY_LO
qpos = ep["mem_query_pos"]; ids[qpos] = key; tgt[qpos] = nsml_val
ep = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in ep.items()}

def local_pred(control):
    with torch.no_grad():
        o = model.run(ep, control)
        return int(o["mem_logits"].argmax(-1).item())

with torch.no_grad():
    lpage = model.nsml_pages[latest // 4].unsqueeze(0)
    lslot = torch.tensor([latest % 4], dtype=torch.long, device=DEV)
    nsml_read = int(model.archive_logits(lpage, lslot).argmax(-1).item())
normal = local_pred("full"); corrupt = local_pred("corrupt")
res = {"chassis": "test_chassis_20m_seed2", "key": key, "nsml_latest_value": nsml_val,
       "nsml_read_value": nsml_read, "local_full": normal, "local_corrupt": corrupt,
       "normal_pass": bool(normal == nsml_val == nsml_read),
       "corrupt_pass": bool(corrupt == nsml_val == nsml_read),
       "note": "cross-check brake prototype: local answer vs NSML latest; not truth verifier; test only; no release"}
open(os.path.join(HERE, "brake_verify_test_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
