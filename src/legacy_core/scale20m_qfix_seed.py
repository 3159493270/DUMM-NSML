# -*- coding: utf-8 -*-
"""3-seed core qfix for independent base seeds 2/3:
base(600) -> qvec + fast/slow zero + 200 full steps -> slot_bias all-pair 100 steps
-> 64 normal/64 overwrite eval. No seed1 keyhead2, no arc/NSML restore.
Diagnostic only; not full qfix11/qfix12/20M completion/factory."""
import json, os, sys, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = int(sys.argv[1])
BASE = os.path.join(HERE, f"scale20m_base_seed{SEED}.pt")
Q9 = os.path.join(HERE, f"scale20m_qfix9_seed{SEED}.pt")
SB = os.path.join(HERE, f"scale20m_qfix_slotbias_seed{SEED}.pt")
OUT = os.path.join(HERE, f"scale20m_qfix_seed{SEED}_results.json")
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def make_eps(cards, dev, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        out.append({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()})
    return out


def eval_plain(model, eps):
    model.eval(); mem = cls = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            o = qf.run_qfix(model, ep, "full"); q = ep["mem_query_pos"]
            mem += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
            cls += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    n = len(eps)
    return {"mem_acc": round(mem / n, 4), "class_acc": round(cls / n, 4),
            "key_acc": round(kw / n, 4), "value_acc": round(vw / n, 4)}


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


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(BASE, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev)
    with torch.no_grad():
        model.fast.zero_(); model.slow.zero_()
    model.eval()
    train_eps = make_eps(cards, dev, 4000, 256)
    eval_eps = make_eps(cards, dev, 5000, 64)
    before = eval_plain(model, eval_eps)
    for n, p in model.named_parameters():
        p.requires_grad_(n not in ("fast", "slow"))
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-4)
    losses = []; t0 = time.time()
    for step in range(1, 201):
        ep = train_eps[(step - 1) % len(train_eps)]
        out = qf.run_qfix(model, ep, "full")
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 100, 200):
            ev = eval_plain(model, eval_eps)
            print("STEP", step, "loss", round(losses[-1], 4), "mem", ev["mem_acc"], "key", ev["key_acc"], flush=True)
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, Q9)
    q9_eval = eval_plain(model, eval_eps)
    # slot_bias stage on qvec class (no arc/NSML restore)
    model2 = load_qvec(Q9).to(dev); model2.eval()
    normal_eps = make_eps(cards, dev, 8000, 64)
    ow_eval = overwrite_eps(cards, 10000, 64)
    ow_train = overwrite_eps(cards, 11000, 64)
    before_sb = {"normal": eval_plain(model2, normal_eps), "overwrite": eval_ow(model2, ow_eval, dev)}
    for n, p in model2.named_parameters():
        p.requires_grad_(n == "slot_bias")
    opt2 = torch.optim.Adam([model2.slot_bias], lr=0.05)
    l2 = []
    for step in range(1, 101):
        ep, _, _ = ow_train[(step - 1) % len(ow_train)]
        o = model2.run(move(ep, dev), "full")
        loss = o["mem_loss"]
        opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model2.parameters(), 1.0); opt2.step()
        l2.append(float(loss.item()))
    after_sb = {"normal": eval_plain(model2, normal_eps), "overwrite": eval_ow(model2, ow_eval, dev),
                "slot_bias": [round(float(x), 4) for x in model2.slot_bias.detach().cpu()]}
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model2.state_dict().items()}}, SB)
    res = {"note": f"Diagnostic only: 3-seed core qfix seed {SEED}; base->qvec200 (no keyhead2)->slot_bias100; no arc/NSML/fast-slow restore; NOT full qfix12/3-seed full/20M completion/factory; no release",
           "seed": SEED, "base_eval": before, "q9_before": before, "q9_eval": q9_eval,
           "q9_losses": [round(losses[i], 4) for i in (0, 99, 199)],
           "q9_total_s": round(time.time() - t0, 1),
           "slot_before": before_sb, "slot_after": after_sb,
           "slot_losses": [round(l2[i], 4) for i in (0, 49, 99)],
           "run_ok": bool(torch.isfinite(torch.tensor(losses + l2)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses + l2)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
