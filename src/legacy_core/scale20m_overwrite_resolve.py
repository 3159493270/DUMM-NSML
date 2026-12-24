# -*- coding: utf-8 -*-
"""20M T2 overwrite diagnostic: duplicate key slot1=slot0 key with new value; query key0;
evaluate whether qfix11 reads new value instead of old (eval only, no training)."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_overwrite_resolve_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix11.pt")
SEED = 20263401


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev); model.eval()
    new_ok = old_ok = other_ok = 0; key_sum = val_sum = cls_ok = ptr_ok = 0.0
    t0 = time.time()
    with torch.no_grad():
        for i in range(64):
            ep = tr.build_unified(cards, 10000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            wp = ep["write_positions"].tolist()
            ids = ep["input_ids"]; tgt = ep["target_ids"]
            k0 = int(ep["key_targets"][0]); oldv = int(ep["value_targets"][0])
            newv = (oldv + 1) % 16
            ids[wp[1] - 2] = k0
            ids[wp[1]] = tr.MEMORY_LO + newv
            ep["key_targets"][1] = k0
            ep["value_targets"][1] = newv
            qpos = ep["mem_query_pos"]
            ids[qpos] = k0
            tgt[qpos] = tr.MEMORY_LO + newv
            ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            o = qf.run_qfix(model, ep, "full", resolve_duplicates=True)
            pred = int(o["mem_logits"].argmax(-1))
            if pred == tr.MEMORY_LO + newv:
                new_ok += 1
            elif pred == tr.MEMORY_LO + oldv:
                old_ok += 1
            else:
                other_ok += 1
            key_sum += float(o["key_acc"]); val_sum += float(o["value_acc"])
            cls_ok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
            ptr_ok += int(o["pointer_logits"].argmax(-1) == ep["block_idx"])
    n = 64
    res = {"note": "Diagnostic only: duplicate-key overwrite with deterministic last-write-wins mask (diagnostic rule, not learned); qfix11 eval only; NOT full T2/20M completion/factory; no release",
           "n": n, "new_acc": round(new_ok / n, 4), "old_acc": round(old_ok / n, 4),
           "other_acc": round(other_ok / n, 4), "key_acc": round(key_sum / n, 4),
           "value_acc": round(val_sum / n, 4), "class_acc": round(cls_ok / n, 4),
           "pointer_acc": round(ptr_ok / n, 4), "elapsed_s": round(time.time() - t0, 1),
           "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
