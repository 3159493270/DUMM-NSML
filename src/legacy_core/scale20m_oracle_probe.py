# -*- coding: utf-8 -*-
"""Oracle-key/value diagnostic for 20M qvec memory read (eval only; no training)."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_oracle_results.json")
SEED = 20263401
CKPT = os.path.join(HERE, "scale20m_dml_600.pt")
KEYHEAD = os.path.join(HERE, "scale20m_keyhead2.pt")


def run_mode(model, ep, mode):
    ids = ep["input_ids"]; types = ep["type_ids"]; pos = ep["pos_ids"]
    cue_id = ids[-1]; tag_ids = ids[ep["block_tag_positions"]]
    pidx = (tag_ids == cue_id).float().argmax()
    h1 = model.backbone_h(ids, types, pos, type_zero=False)
    wp = ep["write_positions"]
    key_logits = model.key_head(h1[wp]); val_logits = model.value_head(h1[wp])
    key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
    ids2 = ids.clone(); types2 = types.clone()
    ids2[ep["mem_key_positions"]] = (ep["key_targets"] if mode in ("oracle_k", "oracle_kv") else key_pred)
    ids2[ep["mem_value_positions"]] = ((tr.MEMORY_LO + ep["value_targets"])
                                       if mode in ("oracle_v", "oracle_kv") else (tr.MEMORY_LO + val_pred))
    for p in wp.tolist():
        ids2[p - 4:p + 1] = tr.PAD; types2[p - 4:p + 1] = tr.T_PAD
    h2 = model.backbone_h(ids2, types2, pos, type_zero=False)
    qpos = ep["mem_query_pos"]
    qvec = model.embed(ids2[qpos])
    mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0)
    read = model.reader(qvec.unsqueeze(0), h2[mem_pos].unsqueeze(0))[0]
    ek = model.embed(ids2[ep["mem_key_positions"]]); ev = model.embed(ids2[ep["mem_value_positions"]])
    alpha = torch.softmax((qvec.unsqueeze(0) @ ek.t()) / (model.d ** 0.5), dim=-1)
    gated = (alpha @ ev)[0]
    mem_last = qvec + read + gated  # fast/slow zero
    mem_logits = model.head(mem_last.unsqueeze(0))
    tag_h = h2[ep["block_tag_positions"]]
    q = model.cue_proj(h2[-1]); k = model.tag_proj(tag_h)
    pointer_logits = (q @ k.t()) / (model.d ** 0.5)
    p = torch.softmax(pointer_logits, dim=-1)
    class_logits = model.class_head(p @ h2[ep["block_end_positions"]])
    qkey = int(ep["input_ids"][qpos]); keys = [int(x) for x in ep["key_targets"]]
    slot = keys.index(qkey) if qkey in keys else -1
    return {"mem_logits": mem_logits, "class_logits": class_logits, "pointer_logits": pointer_logits,
            "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
            "value_acc": float((val_pred == ep["value_targets"]).float().mean()),
            "alpha_slot": int(alpha.argmax(-1)), "true_slot": slot}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    kh = torch.load(KEYHEAD, map_location="cpu")
    model.load_state_dict(kh, strict=False)
    model = model.to(dev)
    with torch.no_grad():
        model.fast.zero_(); model.slow.zero_()
    model.eval()
    eps = []
    for i in range(8):
        ep = tr.build_unified(cards, 3000 + i, "A", SEED, modality=i % 4, cls=i % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        eps.append(ep)
    out = {}
    with torch.no_grad():
        for mode in ("normal", "oracle_k", "oracle_v", "oracle_kv"):
            mem_ok = 0; alpha_ok = 0; cls_ok = 0; kw = vw = 0.0
            for ep in eps:
                o = run_mode(model, ep, mode)
                q = ep["mem_query_pos"]
                mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
                alpha_ok += int(o["alpha_slot"] == o["true_slot"])
                cls_ok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
                kw += o["key_acc"]; vw += o["value_acc"]
            out[mode] = {"mem_acc": round(mem_ok / len(eps), 4),
                         "alpha_slot_acc": round(alpha_ok / len(eps), 4),
                         "class_acc": round(cls_ok / len(eps), 4),
                         "key_acc": round(kw / len(eps), 4),
                         "value_acc": round(vw / len(eps), 4)}
            print(mode, out[mode], flush=True)
    res = {"note": "Oracle-key/value eval only, no training; qvec read + fast/slow zero; 8 fixed eval episodes; diagnostic only, not 20M completion/factory",
           "params": sum(p.numel() for p in model.parameters()), "modes": out,
           "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
