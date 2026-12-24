# -*- coding: utf-8 -*-
"""t3a_v5_toy_car.py — build and run the first T3a v5 toy car.
NOT formal T3a/T3: v12 train only, teacher-forced memory values, provisional
write head, no new holdout, no T2 write head integration, no T3 pass claim.
"""
import json, os, random, time, torch
import torch.nn.functional as F
from t3a_shared_field_pilot import (T3ASharedFieldModel, load_v12_train_cards,
                                    build_episode, MEMORY_LO, MEMORY_HI, V_T3A,
                                    VALUE_POOL)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_toy_car_results.json")
SEEDS = [20261251, 20261252, 20261253]


def eval_phase(model, cards, seed, phase, n=10):
    model.eval(); ok = 0; total = 0; losses = []
    with torch.no_grad():
        for i in range(n):
            ep = build_episode(cards, 1000 + i, phase, seed)
            out = model.forward_episode(ep, control="full")
            mask = ep["loss_mask"]
            logits = out["logits"][mask]
            tgt = ep["target_ids"][mask]
            pred = logits.argmax(-1)
            ok += int((pred == tgt).sum()); total += int(tgt.numel())
            losses.append(float(out["query_loss"]))
    return round(ok / max(1, total), 4), round(sum(losses) / max(1, len(losses)), 4), total


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards()
    res = {"note": "T3a v5 toy car; v12 TRAIN only; teacher-forced memory values; provisional write head; NOT formal T3a/T3; no new source; 3 seeds x 500 steps",
           "seeds": SEEDS, "steps": 500, "n_eval_per_phase": 10, "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        model = T3ASharedFieldModel(use_modality_adapter=False)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        params = sum(p.numel() for p in model.parameters())
        hist = []
        for step in range(1, 501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.forward_episode(ep, control="full")
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step % 100 == 0 or step == 1:
                hist.append({"step": step, "loss": round(float(loss.detach()), 4),
                             "query_loss": round(float(out["query_loss"].detach()), 4),
                             "write_loss": round(float(out["write_loss"].detach()), 4)})
        accs = {}; losses = {}
        for ph in ("A", "B", "C"):
            a, l, n = eval_phase(model, cards, seed, ph, 10)
            accs[ph] = a; losses[ph] = l
        res["runs"].append({"seed": seed, "params": params, "acc": accs, "query_loss": losses,
                            "hist": hist,
                            "field_in_state_dict": "field_ids" in model.state_dict(),
                            "modality_specific_params": sum(p.numel() for n, p in model.named_parameters() if n.startswith("mod_adapters"))})
        print("SEED", seed, "acc", accs, "loss", losses, flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "elapsed_s": res["elapsed_s"], "params": res["runs"][0]["params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
