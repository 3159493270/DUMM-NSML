# -*- coding: utf-8 -*-
"""3-seed 400-step qfix9b + slot_bias 100 steps (all-pair overwrite); same eval.
Core diagnostic; no arc/NSML/fast-slow restore/keyhead; not full qfix12/20M."""
import json, os, sys, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = int(sys.argv[1])
SRC = os.path.join(HERE, f"scale20m_qfix9c_seed{SEED}.pt")
SAVE = os.path.join(HERE, f"scale20m_qfix_slotbias600b_seed{SEED}.pt")
OUT = os.path.join(HERE, f"scale20m_qfix_slotbias600b_seed{SEED}_results.json")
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


def make_normal_eps(cards, base, n):
    return [tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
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
    model = load_qvec(SRC).to(dev); model.eval()
    normal_eval = make_normal_eps(cards, 8000, 64)
    ow_eval = overwrite_eps(cards, 10000, 64)
    ow_train = overwrite_eps(cards, 11000, 64)
    before = {"normal": eval_normal(model, normal_eval, dev),
              "overwrite": eval_ow(model, ow_eval, dev)}
    for n, p in model.named_parameters():
        p.requires_grad_(n == "slot_bias")
    opt = torch.optim.Adam([model.slot_bias], lr=0.05)
    losses = []
    for step in range(1, 201):
        ep, _, _ = ow_train[(step - 1) % len(ow_train)]
        o = model.run(move(ep, dev), "full"); loss = o["mem_loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
    after = {"normal": eval_normal(model, normal_eval, dev),
             "overwrite": eval_ow(model, ow_eval, dev),
             "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()]}
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    res = {"note": f"3-seed 600-step qfix9c + slot_bias200 core seed {SEED}; no arc/NSML/fast-slow restore/keyhead; NOT full qfix12/20M/3-seed full/assembly; no release",
           "seed": SEED, "before": before, "after": after,
           "losses": [round(losses[i], 4) for i in (0, 99, 199)],
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
