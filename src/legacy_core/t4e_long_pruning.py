# -*- coding: utf-8 -*-
"""T4e long pruning: magnitude-prune the consolidated `slow` matrix from T4d
checkpoints at 0/50/75/90/95/99%; evaluate A/B/C/D. No retraining.
NOT full T4/T3/T5/6.8M."""
import json, os, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, POOLS, eval_ph, phash

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4e_long_pruning_results.json")
SEEDS = [20261401, 20261402, 20261403]
RATIOS = [0.0, 0.50, 0.75, 0.90, 0.95, 0.99]


def load_ckpt(seed):
    p = os.path.join(HERE, f"t4d_state_{seed}.pt")
    st = torch.load(p, map_location="cpu", weights_only=True)
    m = T3AFactHiddenCar()
    m.mem_field = torch.zeros(st["mem_field"].shape, dtype=st["mem_field"].dtype)
    m.load_state_dict(st)
    m.eval()
    return m


def prune_slow(model, ratio):
    orig = model.slow.detach().clone()
    flat = orig.flatten()
    n = flat.numel(); keep = int(round(n * (1.0 - ratio)))
    if keep <= 0:
        new = torch.zeros_like(flat)
    elif keep >= n:
        new = flat.clone()
    else:
        _, idx = torch.topk(flat.abs(), keep)
        mask = torch.zeros_like(flat, dtype=torch.bool); mask[idx] = True
        new = torch.where(mask, flat, torch.zeros_like(flat))
    model.slow.data.copy_(new.view_as(orig))
    return int((new == 0).sum()), orig


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4e long pruning: magnitude-prune consolidated slow (T4d checkpoints) at 0/50/75/90/95/99; 3 seeds; A/B/C/D; no retrain; NOT full T4/T3/T5/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed in SEEDS:
        mapping = make_mapping(seed)
        model = load_ckpt(seed)
        base_before = phash(model, exclude=("slow", "fast"))
        slow_before = phash(model)
        row = {"seed": seed, "base_before": base_before, "slow_before": slow_before, "ratios": {}}
        for ratio in RATIOS:
            zeros, orig = prune_slow(model, ratio)
            acc = {ph: eval_ph(model, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
            state_ok = "fast" in model.state_dict() and "slow" in model.state_dict()
            row["ratios"][str(ratio)] = {"A": acc["A"], "B": acc["B"], "C": acc["C"], "D": acc["D"],
                                         "zero_frac": round(zeros / model.slow.numel(), 4),
                                         "state_ok": state_ok,
                                         "slow_hash": phash(model)}
            model.slow.data.copy_(orig)
        row["base_after"] = phash(model, exclude=("slow", "fast"))
        row["base_unchanged"] = row["base_after"] == base_before
        row["slow_restored"] = phash(model) == slow_before
        res["runs"].append(row)
        print("SEED", seed, {r: row["ratios"][str(r)]["A"] for r in RATIOS},
              "base_unchanged", row["base_unchanged"], "slow_restored", row["slow_restored"], flush=True)
    res["mean"] = {str(r): {ph: round(sum(row["ratios"][str(r)][ph] for row in res["runs"]) / len(res["runs"]), 4)
                            for ph in POOLS} for r in RATIOS}
    res["passed_90"] = all(res["mean"]["0.9"][ph] >= 0.70 for ph in POOLS)
    res["base_unchanged_all"] = all(row["base_unchanged"] for row in res["runs"])
    res["slow_restored_all"] = all(row["slow_restored"] for row in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean": res["mean"], "passed_90": res["passed_90"],
                                "base_unchanged_all": res["base_unchanged_all"],
                                "slow_restored_all": res["slow_restored_all"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
