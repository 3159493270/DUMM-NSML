# -*- coding: utf-8 -*-
"""Smoke for test-chassis hand/brake prototype (seed2); confidence gate is NOT truth."""
import json, os, sys, torch
import numpy as np
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec
from hand_brake import gate_of, hand_write

HERE = os.path.dirname(os.path.abspath(__file__)); DEV = dml.device()
N.D = 1280; torch.set_num_threads(6)
cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(DEV); model.eval()
z = np.load(os.path.join(HERE, "nsml_library_seed20263402.npz"))
model.nsml_pages.copy_(torch.from_numpy(z["pages"].astype(np.int64)).to(DEV))
model.nsml_count[0] = int(z["count"][0])
ep = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in
      tr.build_unified(cards, 9000, "A", 20263401, modality=0, cls=1).items()}
before = int(model.nsml_count.item())
g_full = gate_of(model, ep, "full")
g_no = gate_of(model, ep, "no_memory")
g_corr = gate_of(model, ep, "corrupt")
hand = hand_write(model, ep)
res = {"chassis": "test_chassis_20m_seed2", "count_before": before,
       "gate_full": g_full, "gate_no_memory": g_no, "gate_corrupt": g_corr,
       "hand_write": hand, "count_after": int(model.nsml_count.item()),
       "note": "Prototype hand/brake smoke: confidence gate NOT truth verifier; not factory/true interaction; no release"}
open(os.path.join(HERE, "hand_brake_test_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
