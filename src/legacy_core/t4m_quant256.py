# -*- coding: utf-8 -*-
"""T4m: quantize slow/fast to 256 equally spaced levels (min..max) at inference
on T4d checkpoints; no training. 3 seeds. Tests whether 256-level quantization
could explain dynamic-neuron results; current v5 is float32."""
import json, os, time, torch
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import POOLS, eval_ph, phash
from t4e_long_pruning import load_ckpt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4m_quant256_results.json")
SEEDS = [20261401, 20261402, 20261403]
VARIANTS = ["full", "slow256", "fast256", "both256"]


def quant256(t):
    mn = t.min(); mx = t.max()
    if float(mx - mn) < 1e-12:
        return t.clone(), 0.0
    q = torch.round((t - mn) / (mx - mn) * 255.0)
    out = mn + q * (mx - mn) / 255.0
    return out, float((out - t).abs().max())


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4m 256-level inference quantization of slow/fast on T4d checkpoints; 3 seeds; no training; current v5 float32",
           "video_cards_sha256": vsha, "runs": []}
    for seed in SEEDS:
        mapping = make_mapping(seed)
        row = {"seed": seed, "variants": {}}
        for var in VARIANTS:
            m = load_ckpt(seed)
            base_before = phash(m, exclude=("slow", "fast"))
            errs = {}
            if var in ("slow256", "both256"):
                q, errs["slow"] = quant256(m.slow.detach())
                m.slow.data.copy_(q)
            if var in ("fast256", "both256"):
                q, errs["fast"] = quant256(m.fast.detach())
                m.fast.data.copy_(q)
            acc = {ph: eval_ph(m, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
            row["variants"][var] = {"acc": acc, "max_err": errs,
                                     "base_same": base_before == phash(m, exclude=("slow", "fast")),
                                     "state_ok": "fast" in m.state_dict() and "slow" in m.state_dict()}
        res["runs"].append(row)
        print("SEED", seed, {v: row["variants"][v]["acc"] for v in VARIANTS}, flush=True)
    res["mean"] = {v: {ph: round(sum(row["variants"][v]["acc"][ph] for row in res["runs"]) / len(res["runs"]), 4)
                       for ph in POOLS} for v in VARIANTS}
    res["slow256_drop"] = {ph: round(res["mean"]["full"][ph] - res["mean"]["slow256"][ph], 4) for ph in POOLS}
    res["passed"] = all(res["slow256_drop"][ph] <= 0.05 for ph in POOLS)
    res["quantized_all"] = all(row["variants"][v]["max_err"].get("slow", 1.0) > 0
                               for row in res["runs"] for v in ("slow256", "both256"))
    res["base_same_all"] = all(row["variants"][v]["base_same"] for row in res["runs"] for v in VARIANTS)
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean": res["mean"], "slow256_drop": res["slow256_drop"],
                                "passed": res["passed"], "base_same_all": res["base_same_all"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
