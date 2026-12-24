# -*- coding: utf-8 -*-
"""Test-chassis interaction bridge: text commands 写 <key> <value> / 读 <key>.
Uses body + prototype 小家伙NSML library; key/value command level ONLY, not
natural-language chat, not official panel, not factory. No release."""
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


def make_ep(key, value, base=9300):
    ep = tr.build_unified(cards, base, "A", 20263401, modality=0, cls=1)
    wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
    ids[wp[0] - 2] = key; ids[wp[0]] = tr.MEMORY_LO + value
    ep["key_targets"][0] = key; ep["value_targets"][0] = value
    qpos = ep["mem_query_pos"]; ids[qpos] = key; tgt[qpos] = tr.MEMORY_LO + value
    return {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in ep.items()}


def latest_nsml(key):
    with torch.no_grad():
        count = int(model.nsml_count.item())
        pages = model.nsml_pages[:count]
        flat_keys = pages[:, 0::2].reshape(-1).detach().cpu().tolist()
        idxs = [i for i, k in enumerate(flat_keys) if k == key]
        if not idxs:
            return None
        j = max(idxs); page = j // 4; slot = j % 4
        tgt = int(pages[j // 4, 2 * (j % 4) + 1])
        read = int(model.archive_logits(pages[page].unsqueeze(0),
                                       torch.tensor([slot], device=DEV)).argmax(-1).item())
        return {"page": page, "slot": slot, "value_token": tgt, "read_token": read,
                "value": read - tr.MEMORY_LO}


def respond(text):
    parts = str(text).strip().split()
    if len(parts) == 3 and parts[0] == "写":
        key, val = int(parts[1]), int(parts[2])
        if not (0 <= key <= 127 and 0 <= val <= 15):
            return {"ok": False, "reply": "key 0..127 / value 0..15"}
        ep = make_ep(key, val)
        before = int(model.nsml_count.item())
        with torch.no_grad():
            o = model.run(ep, "full", write_nsml=True)
            local = int(o["mem_logits"].argmax(-1).item()) - tr.MEMORY_LO
        latest = latest_nsml(key)
        return {"ok": bool(latest and latest["value"] == val and local == val),
                "reply": f"写 k={key} v={val}; local={local}; NSML={latest['value'] if latest else None}",
                "count": [before, int(model.nsml_count.item())], "local": local, "latest": latest}
    if len(parts) == 2 and parts[0] == "读":
        key = int(parts[1]); latest = latest_nsml(key)
        return {"ok": latest is not None,
                "reply": f"读 k={key} → {latest['value'] if latest else '无记录'}", "latest": latest}
    return {"ok": False, "reply": "只支持：写 <key> <value> / 读 <key>"}


if __name__ == "__main__":
    rows = [respond("写 81 2"), respond("读 81"), respond("写 81 3"), respond("读 81")]
    res = {"chassis": "test_chassis_20m_seed2", "rows": rows,
           "note": "text command bridge (key/value only); NOT natural-language chat/official panel/factory; no release"}
    open(os.path.join(HERE, "interact_bridge_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
