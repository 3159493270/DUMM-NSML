# -*- coding: utf-8 -*-
"""Smoke test for seed2 test chassis: body + external prototype NSML library.
Not factory/true interaction; uses code from _coop (not yet copied)."""
import json, os, sys, torch
import numpy as np
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = dml.device()


def move(ep):
    return {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in ep.items()}


N.D = 1280; torch.set_num_threads(6)
cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(DEV); model.eval()
z = np.load(os.path.join(HERE, "nsml_library_seed20263402.npz"))
model.nsml_pages.copy_(torch.from_numpy(z["pages"].astype(np.int64)).to(DEV))
model.nsml_count[0] = int(z["count"][0])
count = int(model.nsml_count.item())
with torch.no_grad():
    mem = cls = 0; kw = vw = 0.0
    for i in range(64):
        ep = move(tr.build_unified(cards, 5000 + i, "ABC"[i % 3], 20263401, modality=i % 4, cls=i % 4))
        o = model.run(ep, "full"); q = ep["mem_query_pos"]
        mem += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
        cls += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
        kw += float(o["key_acc"]); vw += float(o["value_acc"])
    per = []; ok = total = 0
    pages = model.nsml_pages[600:650]
    for s in range(4):
        logits = model.archive_logits(pages, torch.full((len(pages),), s, dtype=torch.long, device=DEV))
        tgt = pages[:, 2 * s + 1]
        per.append(round(float((logits.argmax(-1) == tgt).float().mean()), 4))
        ok += int((logits.argmax(-1) == tgt).sum()); total += len(pages)
res = {"chassis": "test_chassis_20m_seed2", "count": count, "local_mem": round(mem / 64, 4),
       "local_class": round(cls / 64, 4), "local_key": round(kw / 64, 4), "local_value": round(vw / 64, 4),
       "archive_600_649": {"per_slot": per, "mean": round(ok / total, 4)},
       "note": "smoke only: body+prototype 小家伙NSML library; not full NSML/true interaction/factory; no release"}
open(os.path.join(HERE, "smoke_test_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
