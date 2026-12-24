# -*- coding: utf-8 -*-
"""t3a_v5_t2head_car.py — T3a v5 toy car with T2a's formal value write head.
T2a write head (261-way) trained 1000 steps; its value rows 128..143 are copied
(frozen) into T3a's 16-way memory value head. Keys remain teacher-forced in
the T3a skeleton; NOT full T2 writehead/T3a/T3; v12 train; toy only.
"""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_shared_field_pilot import (T3ASharedFieldModel, load_v12_train_cards,
                                    build_episode, N_MEM_BUCKETS)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_t2head_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def eval_phase(model, cards, seed, phase, n=10):
    model.eval(); ok = 0; total = 0; losses = []
    with torch.no_grad():
        for i in range(n):
            ep = build_episode(cards, 1000 + i, phase, seed)
            out = model.forward_episode(ep, control="full")
            mask = ep["loss_mask"]; logits = out["logits"][mask]; tgt = ep["target_ids"][mask]
            ok += int((logits.argmax(-1) == tgt).sum()); total += int(tgt.numel())
            losses.append(float(out["query_loss"]))
    return round(ok / max(1, total), 4), round(sum(losses) / max(1, len(losses)), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards()
    res = {"note": "T3a v5 toy car with T2a value write head (frozen rows 128..143); keys teacher-forced; v12 TRAIN; 3 seeds x 500 steps; NOT formal T3a/T3",
           "seeds": SEEDS, "t2_seeds": T2_SEEDS, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        # copy T2a value rows (128..143) into a 16-way frozen T3a write head
        W = t2m.write_head.weight.detach()[VAL_LO:VAL_LO + VAL_N].clone()
        b = t2m.write_head.bias.detach()[VAL_LO:VAL_LO + VAL_N].clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3ASharedFieldModel(use_modality_adapter=False)
        old_head = model.write_head
        model.write_head = nn.Linear(W.size(1), VAL_N, bias=True)
        model.write_head.weight.data.copy_(W); model.write_head.bias.data.copy_(b)
        for p in model.write_head.parameters(): p.requires_grad = False
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        hist = []
        for step in range(1, 501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.forward_episode(ep, control="full")
            loss = out["query_loss"]  # T2 head frozen: no write loss gradient
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step % 100 == 0 or step == 1:
                hist.append({"step": step, "loss": round(float(loss.detach()), 4),
                             "query_loss": round(float(out["query_loss"].detach()), 4),
                             "write_loss": round(float(out["write_loss"].detach()), 4)})
        accs = {}; losses = {}
        for ph in ("A", "B", "C"):
            a, l = eval_phase(model, cards, seed, ph, 10); accs[ph] = a; losses[ph] = l
        res["runs"].append({"seed": seed, "t2_seed": t2seed, "params": params, "acc": accs,
                            "query_loss": losses, "hist": hist,
                            "t2_write_head_train_model_write": t2ev["accuracy"]["model_write"],
                            "field_in_state_dict": "field_ids" in model.state_dict(),
                            "frozen_write_head": True})
        print("SEED", seed, "acc", accs, "t2_model_write", t2ev["accuracy"]["model_write"], flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "elapsed_s": res["elapsed_s"], "params": res["runs"][0]["params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
