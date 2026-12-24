# -*- coding: utf-8 -*-
"""Coverage-driven target discovery v0 (no hand-authored lesson/target names):
- enumerate feature domains (push front/beyond, fall root, support removal weight)
- sample a generic random transition pool
- bucket records by observed feature key
- schedule the least-covered key and draw a matching record
- induce rules from selected transitions and test on fresh random pool.
This is coverage over feature keys, not autonomous open-ended curiosity.
Hand-written pixel perception; feedback only; no model/training; not L1."""
import json, os, sys
from collections import defaultdict, Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_rule_field_v0 import RealRuleFieldV0, DIRS
from real_rule_summary_v0 import (perceive, push_front, root_support_of,
                                  support_chain, block_at, induce, evaluate, interventions)

# target keys are generated from feature domains; no hand written lesson list
TARGET_KEYS = ([("push", f, bf) for f in ("none", "light", "heavy") for bf in (True, False)]
               + [("fall", r) for r in ("floor", "agent", "none")]
               + [("removed", w) for w in ("light", "heavy")])


def target_free_of(state, dir_idx=0):
    d = DIRS[dir_idx]
    p = (state["agent"][0] + d[0], state["agent"][1] + d[1])
    # world bounds are checked by env; this is only a feature marker
    return block_at(state, p) is None


def feature_keys(rec):
    keys = []
    if rec["action"] == 4:
        keys.append(("push", rec["front"], bool(rec["beyond_free"])))
        if rec["event"] == "pushed":
            d = DIRS[rec["pre"]["facing"]]
            tgt = block_at(rec["pre"], (rec["pre"]["agent"][0] + d[0],
                                        rec["pre"]["agent"][1] + d[1]))
            if tgt is not None:
                for b in rec["pre"]["blocks"]:
                    if b is tgt:
                        continue
                    if tgt in support_chain(rec["pre"], b):
                        keys.append(("removed", b["weight"]))
    else:
        if len(rec["pre"]["blocks"]) == 1:
            for b in rec["pre"]["blocks"]:
                keys.append(("fall", root_support_of(rec["pre"], b, rec["post"]["agent"])))
    return keys


def sample_record(rng):
    env = RealRuleFieldV0(seed=1)
    stacked = rng.random() < 0.45
    if stacked:
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        agent, facing = ((4, c - 1), 3) if side == 0 else ((4, c + 1), 2)
        env.set_state(agent=agent, facing=facing,
                      blocks=[{"pos": (4, c), "weight": "light"},
                              {"pos": (3, c), "weight": "light" if rng.random() < 0.5 else "heavy"}])
        action = 4
    else:
        cells = [(r, c) for r in range(5) for c in range(5)]
        rng.shuffle(cells)
        # mix one-block and two-block scenes: one-block avoids same-weight
        # matching ambiguity for static fall rules
        n_blocks = 1 if rng.random() < 0.35 else 2
        blocks = [{"pos": cells[i + 1], "weight": "light" if rng.random() < 0.5 else "heavy"}
                  for i in range(n_blocks)]
        env.set_state(agent=cells[0], facing=int(rng.integers(4)), blocks=blocks)
        action = int(rng.integers(5))
    obs = env.obs(); pre = perceive(obs)
    front, beyond = push_front(pre)
    obs, _, _, info = env.step(action); post = perceive(obs)
    return {"pre": pre, "post": post, "action": action,
            "front": front, "beyond_free": bool(beyond), "target_free": True,
            "event": info["event"].split("+")[0], "fell": bool(info.get("fell", False))}


def main():
    rng = np.random.default_rng(20260740)
    pool = []
    for _ in range(6000):
        rec = sample_record(rng)
        rec["_keys"] = feature_keys(rec)
        pool.append(rec)
    buckets = defaultdict(list)
    for rec in pool:
        for k in rec["_keys"]:
            buckets[k].append(rec)
    present = [k for k in TARGET_KEYS if buckets[k]]
    missing = [str(k) for k in TARGET_KEYS if not buckets[k]]
    counts = Counter(); train = []
    for _ in range(240):
        cand = [k for k in present]
        low = min(counts[k] for k in cand)
        cand = [k for k in cand if counts[k] == low]
        k = cand[int(rng.integers(len(cand)))]
        rec = buckets[k][int(rng.integers(len(buckets[k])))]
        train.append({kk: vv for kk, vv in rec.items() if kk != "_keys"})
        counts[k] += 1
    # fresh test pool
    rng2 = np.random.default_rng(20260741)
    test = []
    for _ in range(600):
        rec = sample_record(rng2)
        test.append({kk: vv for kk, vv in rec.items() if kk != "_keys"})
    rules = induce(train)
    out = {"note": "coverage-driven feature-key targets v0; target keys generated from feature domains; generic random pool; hand-written perception; no labels; no model/training; not L1",
           "target_keys": [list(k) for k in TARGET_KEYS],
           "present": [list(k) for k in present], "missing": missing,
           "pool_size": len(pool), "pool_key_buckets": {str(k): len(buckets[k]) for k in sorted(buckets)},
           "train_n": len(train), "scheduler_counts": {str(k): v for k, v in counts.items()},
           "test_n": len(test), "rules": rules, "test": evaluate(rules, test),
           "interventions": interventions(rules)}
    open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("pool_key_buckets", "test")},
                     ensure_ascii=False, indent=1))
    print("TEST", json.dumps(out["test"], ensure_ascii=False))


if __name__ == "__main__":
    main()
