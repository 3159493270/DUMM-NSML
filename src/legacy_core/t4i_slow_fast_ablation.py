# -*- coding: utf-8 -*-
"""T4i: zero slow/fast at inference on T4d checkpoints (no training). 3 seeds.
NOT full T4/T3/T5/6.8M."""
import json, os, time, torch
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import POOLS, eval_ph, phash
from t4e_long_pruning import load_ckpt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4i_slow_fast_ablation_results.json")
SEEDS = [20261401, 20261402, 20261403]
VARIANTS = ["full", "slow0", "fast0", "both0"]


def eval_variant(seed, cards, mapping, variant):
    model = load_ckpt(seed)
    base_before = phash(model, exclude=("slow", "fast"))
    if variant in ("slow0", "both0"):
        model.slow.data.zero_()
    if variant in ("fast0", "both0"):
        model.fast.data.zero_()
    acc = {ph: eval_ph(model, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
    return acc, base_before == phash(model, exclude=("slow", "fast"))


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4i inference ablation zero slow/fast on T4d checkpoints; no training; 3 seeds; NOT full T4/T3/T5/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed in SEEDS:
        mapping = make_mapping(seed)
        row = {"seed": seed, "variants": {}}
        for var in VARIANTS:
            acc, base_same = eval_variant(seed, cards, mapping, var)
            row["variants"][var] = {"acc": acc, "base_same": base_same}
        res["runs"].append(row)
        print("SEED", seed, {v: row["variants"][v]["acc"] for v in VARIANTS}, flush=True)
    res["mean"] = {v: {ph: round(sum(row["variants"][v]["acc"][ph] for row in res["runs"]) / len(res["runs"]), 4)
                       for ph in POOLS} for v in VARIANTS}
    res["passed"] = all(res["mean"]["full"][ph] - res["mean"]["slow0"][ph] >= 0.20 for ph in ("A", "B"))
    res["base_same_all"] = all(row["variants"][v]["base_same"] for row in res["runs"] for v in VARIANTS)
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean": res["mean"], "passed": res["passed"],
                                "base_same_all": res["base_same_all"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
