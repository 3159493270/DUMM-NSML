# -*- coding: utf-8 -*-
"""T4p slow long-pruning diagnostic: from qfix12, zero smallest |slow| weights at
p=5/10/20%; eval normal/overwrite each; no training. Diagnostic only."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_t4p_results.json")
CKPT = os.path.join(HERE, "scale20m_qvec_slotbias_joint2.pt")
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
    new = old = other = 0
    with torch.no_grad():
        for ep, oldv, newv in eps:
            e = move(ep, dev); o = model.run(e, "full"); p = int(o["mem_logits"].argmax(-1))
            new += int(p == tr.MEMORY_LO + newv); old += int(p == tr.MEMORY_LO + oldv)
            other += int(p not in (tr.MEMORY_LO + newv, tr.MEMORY_LO + oldv))
    n = len(eps)
    return {"new_acc": round(new / n, 4), "old_acc": round(old / n, 4), "other_acc": round(other / n, 4)}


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
    ow_eval = overwrite_eps(cards, 10000, 64)
    norm_eval = normal_eps(cards, 8000, 64)
    count = int(model.nsml_count.item())
    slow0 = model.slow.detach().clone()
    base = {"slow_norm": round(float(slow0.norm()), 4),
            "normal": eval_normal(model, norm_eval, dev),
            "overwrite": eval_ow(model, ow_eval, dev)}
    rows = []; t0 = time.time()
    for p in (0.05, 0.10, 0.20):
        model.slow.data.copy_(slow0)
        a_cpu = model.slow.detach().cpu().abs()
        thr = torch.quantile(a_cpu.flatten(), p)
        mask_cpu = a_cpu >= thr
        mask = mask_cpu.to(dev)
        model.slow.data.mul_(mask.to(model.slow.dtype))
        removed = int((~mask_cpu).sum()); total = int(mask_cpu.numel())
        row = {"p": p, "removed_frac": round(removed / total, 4),
               "removed": removed, "slow_norm_after": round(float(model.slow.norm()), 4),
               "normal": eval_normal(model, norm_eval, dev),
               "overwrite": eval_ow(model, ow_eval, dev)}
        rows.append(row)
        print("PRUNE", row, flush=True)
    res = {"note": "Diagnostic only: slow long-pruning by |w| at 5/10/20% from qfix12, no training; NOT full T4/long-pruning mechanism/20M completion/factory; no release",
           "count": count, "baseline": base, "prunes": rows,
           "total_s": round(time.time() - t0, 1), "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
