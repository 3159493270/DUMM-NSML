# -*- coding: utf-8 -*-
"""T4g: T4d checkpoints; prune slow 90%, regrow 5% of zero slow entries
(random small), freeze all but slow, replay A/B/C/D 100 steps; 3 seeds.
NOT full T4/T3/T5/6.8M."""
import json, os, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, POOLS, eval_ph, phash
from t4e_long_pruning import load_ckpt, prune_slow

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4g_prune_regrow_results.json")
SEEDS = [20261401, 20261402, 20261403]
RATIO = 0.90
REGROW = 0.05
REPLAY_STEPS = 100


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4g: T4d checkpoints, prune slow 90%, regrow 5% zero entries random small, freeze all but slow, A/B/C/D replay 100; 3 seeds; NOT full T4/T3/T5/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed in SEEDS:
        mapping = make_mapping(seed)
        model = load_ckpt(seed)
        base_before = phash(model, exclude=("slow", "fast"))
        slow_before = phash(model)
        zeros, orig = prune_slow(model, RATIO)
        # regrow 5% of zero entries
        flat = model.slow.data.view(-1)
        zidx = (flat == 0).nonzero(as_tuple=False).flatten()
        k = max(1, int(zidx.numel() * REGROW))
        gen = torch.Generator().manual_seed(seed + 123)
        pick = zidx[torch.randperm(zidx.numel(), generator=gen)[:k]]
        flat[pick] = torch.randn(k, generator=gen) * 0.02
        grown = int(k)
        pruned_acc = {ph: eval_ph(model, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
        for n, p in model.named_parameters():
            p.requires_grad_(n == "slow")
        opt = torch.optim.Adam([model.slow], lr=1e-3); model.eval()
        phases = list(POOLS)
        for step in range(1, REPLAY_STEPS + 1):
            ph = phases[(step - 1) % 4]
            ep = build_ep(cards, (step + seed + 11000) % 200, ph, seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([model.slow], 1.0); opt.step()
        base_after = phash(model, exclude=("slow", "fast")); slow_after = phash(model)
        rec = {ph: eval_ph(model, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
        row = {"seed": seed, "prune_ratio": RATIO, "grown": grown,
               "pruned_regrow": pruned_acc, "recovered": rec,
               "base_unchanged": base_before == base_after,
               "slow_changed": slow_before != slow_after,
               "fast_slow_state": "fast" in model.state_dict() and "slow" in model.state_dict(),
               "slow_norm": round(float(model.slow.norm()), 3)}
        res["runs"].append(row)
        print("SEED", seed, "grown", grown, "regrow", row["pruned_regrow"], "recovered", row["recovered"],
              "base_same", row["base_unchanged"], "slow_changed", row["slow_changed"], flush=True)
    res["mean_regrow"] = {ph: round(sum(r["pruned_regrow"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["mean_recovered"] = {ph: round(sum(r["recovered"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["passed"] = all(res["mean_recovered"][ph] >= 0.85 for ph in POOLS) and all(r["grown"] > 0 for r in res["runs"])
    res["base_unchanged_all"] = all(r["base_unchanged"] for r in res["runs"])
    res["slow_changed_all"] = all(r["slow_changed"] for r in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"regrow": res["mean_regrow"], "recovered": res["mean_recovered"],
                                "passed": res["passed"], "base_unchanged_all": res["base_unchanged_all"],
                                "slow_changed_all": res["slow_changed_all"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
