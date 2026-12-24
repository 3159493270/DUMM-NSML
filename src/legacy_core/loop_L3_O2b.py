# -*- coding: utf-8 -*-
"""loop_L3_O2b.py: 3-seed A-only backbone stability check on Gate2d task (NOT a gate)."""
import json, os, time
import torch
from loop_L0_O2_op2 import Op2Model, train_A, eval_A

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "loop_L3_O2b_results.json")
SEEDS = [20261221, 20261222, 20261223]
KINDS = ["gru1", "gru2", "tf1", "tf2"]


def main():
    res = {"note": "L3 O2b: operator-2 backbone 3-seed A-only stability on Gate2d synthetic task; NOT a gate; no B; no comments",
           "task": "Gate2d synthetic (16 slots, 32-token keys, score_scale=4, 700 steps, 4 queries/step, 50 eval episodes)",
           "seeds": SEEDS, "chance": 0.0625, "backbones": {k: {} for k in KINDS}}
    for kind in KINDS:
        rows = []
        for seed in SEEDS:
            t0 = time.time()
            m, la, ga, nfa, tA = train_A(kind, seed, torch.Generator().manual_seed(seed + 11))
            a_full, a_off, ep_full, ep_off, tAe = eval_A(m, seed)
            row = {"seed": seed, "params": sum(p.numel() for p in m.parameters()),
                   "A_full": round(a_full, 4), "A_memoff": round(a_off, 4),
                   "A_gap": round(a_full - a_off, 4), "train_s": round(tA, 2),
                   "nonfinite": int(nfa), "elapsed_s": round(time.time() - t0, 2)}
            rows.append(row); print("KIND", kind, "SEED", seed, row, flush=True)
        vals = [r["A_full"] for r in rows]
        mean = sum(vals) / len(vals); std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        res["backbones"][kind] = {"params": rows[0]["params"], "runs": rows,
                                  "A_full_mean": round(mean, 4), "A_full_std": round(std, 4)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("SUMMARY", {k: {kk: v[kk] for kk in ("params", "A_full_mean", "A_full_std")} for k, v in res["backbones"].items()}, flush=True)


if __name__ == "__main__":
    main()
