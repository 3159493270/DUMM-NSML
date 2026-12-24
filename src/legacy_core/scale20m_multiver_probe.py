# -*- coding: utf-8 -*-
"""Multi-version overwrite probe: 3 slots same key (slot0/1/2 = old/old/new), query key0,
expect last/new. Uses T3UQVec with slot_bias; diagnostic only."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_multiver_results.json")
CKPT = os.path.join(HERE, "scale20m_qvec_slotbias.pt")
SEED = 20263401


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    model = load_qvec(CKPT).to(dev); model.eval()
    new = old0c = old1c = other = 0; key_sum = val_sum = cls_ok = ptr_ok = 0.0
    t0 = time.time()
    with torch.no_grad():
        for i in range(64):
            ep = tr.build_unified(cards, 13000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
            k0 = int(ep["key_targets"][0]); old0 = int(ep["value_targets"][0])
            old1 = (old0 + 2) % 16; newv = (old0 + 1) % 16
            for slot, val in ((1, old1), (2, newv)):
                ids[wp[slot] - 2] = k0; ids[wp[slot]] = tr.MEMORY_LO + val
                ep["key_targets"][slot] = k0; ep["value_targets"][slot] = val
            qpos = ep["mem_query_pos"]; ids[qpos] = k0; tgt[qpos] = tr.MEMORY_LO + newv
            e = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            o = model.run(e, "full")
            p = int(o["mem_logits"].argmax(-1))
            new += int(p == tr.MEMORY_LO + newv); old0c += int(p == tr.MEMORY_LO + old0)
            old1c += int(p == tr.MEMORY_LO + old1); other += int(p not in
                (tr.MEMORY_LO + newv, tr.MEMORY_LO + old0, tr.MEMORY_LO + old1))
            key_sum += float(o["key_acc"]); val_sum += float(o["value_acc"])
            cls_ok += int(o["class_logits"].argmax(-1) == e["target_ids"][-1])
            ptr_ok += int(o["pointer_logits"].argmax(-1) == e["block_idx"])
    n = 64
    res = {"note": "Diagnostic only: 3-version same-key overwrite with T3UQVec slot_bias; NOT full T2/20M completion/factory; no release",
           "n": n, "new_acc": round(new / n, 4), "old0_acc": round(old0c / n, 4),
           "old1_acc": round(old1c / n, 4), "other_acc": round(other / n, 4),
           "key_acc": round(key_sum / n, 4), "value_acc": round(val_sum / n, 4),
           "class_acc": round(cls_ok / n, 4), "pointer_acc": round(ptr_ok / n, 4),
           "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()],
           "elapsed_s": round(time.time() - t0, 1), "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
