# -*- coding: utf-8 -*-
"""Coverage-driven automatic curriculum v0 for RealRuleField.
The scheduler tracks target coverage and prerequisites, and asks for a scene
family with lowest coverage whose prerequisites are met. Scene coordinates are
randomized; there are no fixed hand-written positions. The target list itself
is still hand-authored (curriculum metadata), not autonomous discovery.
No labels in observations; feedback only. Not L1."""
import json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_rule_field_v0 import RealRuleFieldV0, DIRS
from real_rule_summary_v0 import perceive, push_front, induce, evaluate, interventions

# target prerequisite graph (hand-authored curriculum metadata)
PREREQ = {
    "push_light_free": [],
    "push_heavy": [],
    "no_block": [],
    "push_light_blocked": ["push_light_free"],
    "stable_floor": [],
    "unsupported_fall": [],
    "agent_stable": [],
    "agent_support_fall": ["agent_stable"],
    "stack_support_removed": ["push_light_free", "agent_stable"],
}


def build_scene(target, rng):
    env = RealRuleFieldV0(seed=1)
    if target == "push_light_free":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        agent, facing = ((4, c - 1), 3) if side == 0 else ((4, c + 1), 2)
        env.set_state(agent=agent, facing=facing,
                      blocks=[{"pos": (4, c), "weight": "light"}])
        action = 4
    elif target == "push_heavy":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        agent, facing = ((4, c - 1), 3) if side == 0 else ((4, c + 1), 2)
        env.set_state(agent=agent, facing=facing,
                      blocks=[{"pos": (4, c), "weight": "heavy"}])
        action = 4
    elif target == "no_block":
        c = int(rng.integers(0, 5))
        env.set_state(agent=(4, c), facing=3,
                      blocks=[{"pos": (4, 4 if c != 4 else 0), "weight": "heavy"}])
        action = 4
    elif target == "push_light_blocked":
        c = int(rng.integers(1, 4))
        env.set_state(agent=(4, c - 1), facing=3,
                      blocks=[{"pos": (4, c), "weight": "light"},
                              {"pos": (4, c + 1), "weight": "heavy"}])
        action = 4
    elif target == "stack_support_removed":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        agent, facing = ((4, c - 1), 3) if side == 0 else ((4, c + 1), 2)
        upper = "light" if rng.random() < 0.5 else "heavy"
        env.set_state(agent=agent, facing=facing,
                      blocks=[{"pos": (4, c), "weight": "light"},
                              {"pos": (3, c), "weight": upper}])
        action = 4
    elif target == "stable_floor":
        c = int(rng.integers(0, 5)); agent_c = (c + 1) % 5
        env.set_state(agent=(4, agent_c), facing=0,
                      blocks=[{"pos": (4, c), "weight": "light" if rng.random() < 0.5 else "heavy"}])
        action = 0 if agent_c != c else 1
    elif target == "agent_stable":
        c = int(rng.integers(0, 5))
        # agent below the block; move up is blocked by the block, so agent stays
        env.set_state(agent=(3, c), facing=0,
                      blocks=[{"pos": (2, c), "weight": "light"}])
        action = 0
    elif target == "agent_support_fall":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        action = 2 if side == 0 else 3
        env.set_state(agent=(4, c), facing=action,
                      blocks=[{"pos": (3, c), "weight": "light"}])
    elif target == "unsupported_fall":
        c = int(rng.integers(0, 5))
        env.set_state(agent=(4, (c + 1) % 5), facing=0,
                      blocks=[{"pos": (1, c), "weight": "light"}])
        action = 0
    else:
        raise ValueError(target)
    pre = perceive(env.obs())
    front, beyond_free = push_front(pre)
    obs, _, _, info = env.step(action)
    post = perceive(obs)
    return {"pre": pre, "post": post, "action": action,
            "front": front, "beyond_free": bool(beyond_free),
            "target_free": True,
            "event": info["event"].split("+")[0],
            "fell": bool(info.get("fell", False))}


def run_curriculum(n=140, seed=20260730):
    rng = np.random.default_rng(seed)
    counts = defaultdict(int); recs = []; order = []
    for _ in range(n):
        eligible = [t for t in PREREQ if all(counts[p] >= 1 for p in PREREQ[t])]
        # lowest coverage first; random tie-break
        low = min(counts[t] for t in eligible)
        cand = [t for t in eligible if counts[t] == low]
        target = cand[int(rng.integers(len(cand)))]
        recs.append(build_scene(target, rng))
        counts[target] += 1; order.append(target)
    return recs, dict(counts), order


def main():
    train, counts, order = run_curriculum(160, seed=20260730)
    test, test_counts, _ = run_curriculum(80, seed=20260731)
    rules = induce(train)
    out = {"note": "coverage-driven procedural curriculum v0; target list hand-authored; random coordinates; no labels; no model/training; not L1",
           "prereq": PREREQ, "train_target_counts": counts,
           "test_target_counts": test_counts, "train_n": len(train), "test_n": len(test),
           "rules": rules, "test": evaluate(rules, test),
           "interventions": interventions(rules), "order_head": order[:30]}
    open(os.path.join(HERE, "real_rule_auto_curriculum_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "order_head"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
