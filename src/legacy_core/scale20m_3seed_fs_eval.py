# -*- coding: utf-8 -*-
"""Full-ish 3-seed eval after fast/slow restore: seed1 qfix12 vs seed2/3 qfix_fs.
Same normal/overwrite/archive eval; not identical training protocol (seed1 has keyhead,
different qfix history); diagnostic only; not 20M completion/factory."""
import json, os, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_3seed_fs_eval_results.json")
CKPTS = {
    20263401: "scale20m_qvec_slotbias_joint2.pt",
    20263402: "scale20m_qfix_fs_seed20263402.pt",
    20263403: "scale20m_qfix_fs_seed20263403.pt",
}
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def move(ep, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}


def normal_eps(cards, base, seed, n=64):
    return [tr.build_unified(cards, base + i, "ABC"[i % 3], seed, modality=i % 4, cls=i % 4)
            for i in range(n)]


def overwrite_eps(cards, base, seed, n=64):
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


def eval_arch(model, pages, dev):
    per = []; ok = total = 0
    with torch.no_grad():
        for s in range(4):
            logits = model.archive_logits(pages, torch.full((len(pages),), s, dtype=torch.long, device=dev))
            tgt = pages[:, 2 * s + 1]
            per.append(round(float((logits.argmax(-1) == tgt).float().mean()), 4))
            ok += int((logits.argmax(-1) == tgt).sum()); total += len(pages)
    return {"per_slot": per, "mean": round(ok / max(1, total), 4), "n_pages": len(pages)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed, fn in CKPTS.items():
        p = os.path.join(HERE, fn)
        model = load_qvec(p).to(dev); model.eval()
        count = int(model.nsml_count.item())
        row = {"seed": seed, "checkpoint": fn, "count": count,
               "normal": eval_normal(model, normal_eps(cards, 8000, seed, 64), dev),
               "overwrite": eval_ow(model, overwrite_eps(cards, 10000, seed, 64), dev),
               "archive_600_649": eval_arch(model, model.nsml_pages[600:650], dev)}
        rows.append(row); print("SEED", row, flush=True)
    res = {"note": "Diagnostic only: full-ish 3-seed eval after fs restore; seed1 qfix12 vs seed2/3 fs; protocols not identical; not 20M completion/factory; no release",
           "rows": rows, "run_ok": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
