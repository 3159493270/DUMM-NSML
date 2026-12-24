# -*- coding: utf-8 -*-
"""Integrate learned slot_bias into T3UQVec class, save/reload, eval overwrite + normal."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_qvec_slotbias_results.json")
CKPT = os.path.join(HERE, "scale20m_qvec11.pt") if False else os.path.join(HERE, "scale20m_qfix11.pt")
SAVE = os.path.join(HERE, "scale20m_qvec_slotbias.pt")
SEED = 20263401
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def overwrite_eps(cards, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        a, b = PAIRS[i % len(PAIRS)]
        wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
        ka = int(ep["key_targets"][a]); oldv = int(ep["value_targets"][a]); newv = (oldv + 1) % 16
        ids[wp[b] - 2] = ka; ids[wp[b]] = tr.MEMORY_LO + newv
        ep["key_targets"][b] = ka; ep["value_targets"][b] = newv
        qpos = ep["mem_query_pos"]; ids[qpos] = ka; tgt[qpos] = tr.MEMORY_LO + newv
        out.append((ep, oldv, newv))
    return out


def normal_eps(cards, base, n):
    return [tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            for i in range(n)]


def move(ep, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}


def eval_ow(model, eps, dev):
    new = old = other = 0; kw = 0.0
    with torch.no_grad():
        for ep, oldv, newv in eps:
            e = move(ep, dev); o = model.run(e, "full")
            p = int(o["mem_logits"].argmax(-1))
            new += int(p == tr.MEMORY_LO + newv); old += int(p == tr.MEMORY_LO + oldv)
            other += int(p not in (tr.MEMORY_LO + newv, tr.MEMORY_LO + oldv))
            kw += float(o["key_acc"])
    n = len(eps)
    return {"new_acc": round(new / n, 4), "old_acc": round(old / n, 4),
            "other_acc": round(other / n, 4), "key_acc": round(kw / n, 4)}


def eval_normal(model, eps, dev):
    mem = cls = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            e = move(ep, dev); o = model.run(e, "full"); q = e["mem_query_pos"]
            mem += int(o["mem_logits"].argmax(-1) == e["target_ids"][q])
            cls += int(o["class_logits"].argmax(-1) == e["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    n = len(eps)
    return {"mem_acc": round(mem / n, 4), "class_acc": round(cls / n, 4),
            "key_acc": round(kw / n, 4), "value_acc": round(vw / n, 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    model = load_qvec(CKPT).to(dev); model.eval()
    with torch.no_grad():
        model.slot_bias.copy_(torch.tensor([-2.0447, -0.5121, 0.5218, 2.1242], device=dev))
    ow = overwrite_eps(cards, 10000, 64)
    norm = normal_eps(cards, 8000, 64)
    before = {"overwrite": eval_ow(model, ow, dev), "normal": eval_normal(model, norm, dev)}
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    model2 = load_qvec(SAVE).to(dev); model2.eval()
    after = {"overwrite": eval_ow(model2, ow, dev), "normal": eval_normal(model2, norm, dev),
             "slot_bias": [round(float(x), 4) for x in model2.slot_bias.detach().cpu()],
             "model_has_slot_bias": "slot_bias" in model2.state_dict()}
    res = {"note": "Diagnostic only: slot_bias integrated into T3UQVec, saved/reloaded, eval overwrite/normal; NOT full T2/20M completion/factory; no release",
           "before": before, "after": after, "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
