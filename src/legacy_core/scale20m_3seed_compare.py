# -*- coding: utf-8 -*-
"""Compare 3-seed core qfix slot_bias checkpoints on the same normal/overwrite
eval (64 each). Diagnostic only; no training; not full qfix12/20M completion."""
import json, os, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_3seed_compare_results.json")
SEEDS = [20263401, 20263402, 20263403]
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def overwrite_eps(cards, base, seed, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], seed, modality=i % 4, cls=i % 4)
        a, b = PAIRS[i % len(PAIRS)]
        wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
        ka = int(ep["key_targets"][a]); oldv = int(ep["value_targets"][a]); newv = (oldv + 1) % 16
        ids[wp[b] - 2] = ka; ids[wp[b]] = tr.MEMORY_LO + newv
        ep["key_targets"][b] = ka; ep["value_targets"][b] = newv
        qpos = ep["mem_query_pos"]; ids[qpos] = ka; tgt[qpos] = tr.MEMORY_LO + newv
        out.append((ep, oldv, newv))
    return out


def normal_eps(cards, base, seed, n):
    return [tr.build_unified(cards, base + i, "ABC"[i % 3], seed, modality=i % 4, cls=i % 4)
            for i in range(n)]


def move(ep, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}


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


def eval_ow(model, eps, dev):
    new = old = other = 0
    with torch.no_grad():
        for ep, oldv, newv in eps:
            e = move(ep, dev); o = model.run(e, "full"); p = int(o["mem_logits"].argmax(-1))
            new += int(p == tr.MEMORY_LO + newv); old += int(p == tr.MEMORY_LO + oldv)
            other += int(p not in (tr.MEMORY_LO + newv, tr.MEMORY_LO + oldv))
    n = len(eps)
    return {"new_acc": round(new / n, 4), "old_acc": round(old / n, 4), "other_acc": round(other / n, 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    rows = []; missing = []
    for seed in SEEDS:
        p = os.path.join(HERE, f"scale20m_qfix_slotbias_seed{seed}.pt")
        if not os.path.exists(p):
            missing.append(seed); continue
        model = load_qvec(p).to(dev); model.eval()
        normal = normal_eps(cards, 8000, seed, 64)
        ow = overwrite_eps(cards, 10000, seed, 64)
        rows.append({"seed": seed,
                     "normal": eval_normal(model, normal, dev),
                     "overwrite": eval_ow(model, ow, dev),
                     "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()]})
        print("SEED", seed, rows[-1], flush=True)
    res = {"note": "Diagnostic only: 3-seed core qfix slot_bias comparison, 64 normal/64 overwrite each; no training; not full qfix12/20M/3-seed full/assembly; no release",
           "seeds": rows, "missing": missing,
           "run_ok": len(missing) == 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
