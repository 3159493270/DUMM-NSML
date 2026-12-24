# -*- coding: utf-8 -*-
"""3 data-seed robustness of 4-param slot_bias (base fixed qfix11); not independent
base seeds. Train 50 steps each on different overwrite train sets; eval fixed sets.
Diagnostic only."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_slotbias_seeds_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix11.pt")
SEED = 20263401
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
TRAIN_BASES = [11000, 11400, 11800]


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
    normal_eval = normal_eps(cards, 8000, 64)
    rows = []
    for dseed, base in enumerate(TRAIN_BASES, 1):
        with torch.no_grad():
            model.slot_bias.zero_()
        for n, p in model.named_parameters():
            p.requires_grad_(n == "slot_bias")
        opt = torch.optim.Adam([model.slot_bias], lr=0.05)
        train = overwrite_eps(cards, base, 64)
        losses = []; t0 = time.time()
        for step in range(1, 51):
            ep, _, _ = train[(step - 1) % len(train)]
            e = move(ep, dev); o = model.run(e, "full"); loss = o["mem_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        row = {"data_seed": dseed, "train_base": base,
               "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()],
               "overwrite_eval": eval_ow(model, ow_eval, dev),
               "normal_eval": eval_normal(model, normal_eval, dev),
               "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
               "total_s": round(time.time() - t0, 1)}
        rows.append(row)
        print("SEED", dseed, row, flush=True)
    res = {"note": "Diagnostic only: 3 data seeds for 4-param slot_bias on FIXED base qfix11 (not independent base seeds); NOT full T2/20M completion/factory; no release",
           "base": "scale20m_qfix11.pt", "rows": rows,
           "passed": all(r["overwrite_eval"]["new_acc"] >= 0.9 for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
