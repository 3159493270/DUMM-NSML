# -*- coding: utf-8 -*-
"""Slow-loop summarizer v0 over RealRuleFieldV0 trajectories.
Perception: hand-written pixel segmentation (agent/light/heavy/facing); NOT learned.
Feedback: env event/fell only; no reward table. Induce push/move/fall rules from
train seeds, test on held-out seeds, and run intervention checks.
This is a rule-induction v0, not the neural field/L1."""
import json, os, sys
from collections import defaultdict, Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_rule_field_v0 import RealRuleFieldV0, DIRS, FLOOR, COLS, ROWS, CELL, BG


def perceive(obs):
    img = obs.astype(int); agent = None; blocks = []
    for r in range(FLOOR):
        for c in range(COLS):
            cell = img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
            white = (cell[..., 0] > 225) & (cell[..., 1] > 225) & (cell[..., 2] > 225)
            blue = (cell[..., 2] > 200) & (cell[..., 0] < 170) & (cell[..., 1] > 130)
            orange = (cell[..., 0] > 180) & (cell[..., 1] > 60) & (cell[..., 1] < 165) & (cell[..., 2] < 110)
            if white.sum() > 8:
                agent = (r, c)
            if blue.sum() > 8:
                blocks.append({"pos": (r, c), "weight": "light"})
            if orange.sum() > 8:
                blocks.append({"pos": (r, c), "weight": "heavy"})
    facing = 0
    if agent is not None:
        r, c = agent
        cell = img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
        # ignore the dark border; the only interior dark pixels are the facing notch
        inner = cell[1:-1, 1:-1]
        dark = (inner[..., 0] + inner[..., 1] + inner[..., 2]) < 90
        ys, xs = np.where(dark)
        if len(ys):
            dy = ys.mean() - (inner.shape[0] - 1) / 2
            dx = xs.mean() - (inner.shape[1] - 1) / 2
            if abs(dy) >= abs(dx):
                facing = 0 if dy < 0 else 1
            else:
                facing = 2 if dx < 0 else 3
    return {"agent": agent, "facing": facing, "blocks": blocks}


def block_at(state, pos, ignore=None):
    for b in state["blocks"]:
        if b is ignore:
            continue
        if b["pos"] == pos:
            return b
    return None


def push_front(state):
    d = DIRS[state["facing"]]
    ar, ac = state["agent"][0] + d[0], state["agent"][1] + d[1]
    b = block_at(state, (ar, ac))
    if b is None:
        front = "none"; beyond_free = False
    else:
        front = b["weight"]
        br, bc = b["pos"][0] + d[0], b["pos"][1] + d[1]
        beyond_free = (0 <= br < FLOOR and 0 <= bc < COLS
                       and block_at(state, (br, bc), ignore=b) is None)
    return front, beyond_free


def support_of(state, block, agent):
    r, c = block["pos"]; below = (r + 1, c)
    if r + 1 >= FLOOR:
        return "floor"
    if block_at(state, below, ignore=block):
        return "block"
    if agent == below:
        return "agent"
    return "none"


def root_support_of(state, block, agent, seen=None):
    """Follow the support chain to its root: floor / agent / none."""
    r, c = block["pos"]; below = (r + 1, c)
    if r + 1 >= FLOOR:
        return "floor"
    if agent == below:
        return "agent"
    b = block_at(state, below, ignore=block)
    if b is None:
        return "none"
    return root_support_of(state, b, agent, seen)


def support_chain(state, block):
    """Blocks directly/indirectly supporting this block (below it)."""
    chain = []; cur = block
    while True:
        r, c = cur["pos"]; below = (r + 1, c)
        if r + 1 >= FLOOR or state["agent"] == below:
            break
        nb = block_at(state, below, ignore=cur)
        if nb is None:
            break
        chain.append(nb); cur = nb
    return chain


def match_fell(pre_block, post_blocks):
    """Match a pre block to the nearest same-weight post block (handles
    same-weight multi-block scenes) and return whether it moved down."""
    cands = [b for b in post_blocks if b["weight"] == pre_block["weight"]]
    if not cands:
        return False
    br, bc = pre_block["pos"]
    best = min(cands, key=lambda b: abs(b["pos"][0] - br) + abs(b["pos"][1] - bc))
    return best["pos"][0] > br


def collect(env, rng, episodes=80):
    recs = []
    for ep in range(episodes):
        obs, _ = env.reset(); pre = perceive(obs); done = False
        while not done:
            action = int(rng.integers(5))
            front, beyond_free = push_front(pre)
            d = DIRS[pre["facing"]]
            target = (pre["agent"][0] + d[0], pre["agent"][1] + d[1])
            target_free = (0 <= target[0] < FLOOR and 0 <= target[1] < COLS
                           and block_at(pre, target) is None)
            obs2, _, done, info = env.step(action)
            post = perceive(obs2)
            base_event = info["event"].split("+")[0]
            recs.append({"pre": pre, "post": post, "action": action,
                         "front": front, "beyond_free": bool(beyond_free),
                         "target_free": bool(target_free),
                         "event": base_event, "fell": bool(info.get("fell", False))})
            pre = post
    return recs


def collect_curriculum(env, rng, episodes=40):
    """Targeted contact curriculum: place a light block under a light block,
    agent beside the lower one, and push the lower block once (no labels;
    only raw obs + world feedback). Exposes support-removal composition."""
    recs = []
    for ep in range(episodes):
        c = int(rng.integers(1, 4))          # c=1..3, so lower can move right
        env.set_state(agent=(4, c - 1), facing=3,
                      blocks=[{"pos": (4, c), "weight": "light"},
                              {"pos": (3, c), "weight": "heavy"}])
        obs = env.obs(); pre = perceive(obs)
        obs2, _, _, info = env.step(4)       # push the lower block
        post = perceive(obs2)
        recs.append({"pre": pre, "post": post, "action": 4,
                     "front": "light", "beyond_free": True, "target_free": True,
                     "event": info["event"].split("+")[0],
                     "fell": bool(info.get("fell", False))})
    return recs


def collect_auto_curriculum(env, rng, episodes=80):
    """Procedural curriculum (no hand-fixed coordinates):
    random column with a support chain, random upper weight (light/heavy),
    random left/right agent side, one push probe. Same-weight stacks included."""
    recs = []
    for ep in range(episodes):
        c = int(rng.integers(1, 4))
        side = int(rng.integers(2))  # 0 = agent left, 1 = agent right
        if side == 0:
            agent, facing = (4, c - 1), 3
        else:
            agent, facing = (4, c + 1), 2
        upper_w = "light" if rng.random() < 0.5 else "heavy"
        env.set_state(agent=agent, facing=facing,
                      blocks=[{"pos": (4, c), "weight": "light"},
                              {"pos": (3, c), "weight": upper_w}])
        obs = env.obs(); pre = perceive(obs)
        obs2, _, _, info = env.step(4)
        post = perceive(obs2)
        recs.append({"pre": pre, "post": post, "action": 4,
                     "front": "light", "beyond_free": True, "target_free": True,
                     "event": info["event"].split("+")[0],
                     "fell": bool(info.get("fell", False))})
    return recs


def induce(recs):
    push = defaultdict(Counter); move = defaultdict(Counter); fall = defaultdict(Counter)
    removed = defaultdict(Counter)
    for r in recs:
        a = r["action"]
        pre_b = {b["weight"]: b for b in r["pre"]["blocks"]}
        post_b = {b["weight"]: b for b in r["post"]["blocks"]}
        if a == 4:
            push[(r["front"], r["beyond_free"])][r["event"]] += 1
            # compositional rule: a successful push moves a block that is in
            # another block's support chain -> that upper block loses support.
            if r["event"] == "pushed":
                d = DIRS[r["pre"]["facing"]]
                target = block_at(r["pre"], (r["pre"]["agent"][0] + d[0],
                                             r["pre"]["agent"][1] + d[1]))
                if target is not None:
                    for b in r["pre"]["blocks"]:
                        if b is target:
                            continue
                        if target in support_chain(r["pre"], b):
                            fell = match_fell(b, r["post"]["blocks"])
                            removed[True][int(fell)] += 1
            continue
        elif a in (0, 1, 2, 3):
            move[r["target_free"]][r["event"]] += 1
        # static support rules only for non-push steps; one block avoids
        # same-weight matching ambiguity
        if len(r["pre"]["blocks"]) != 1:
            continue
        for b in r["pre"]["blocks"]:
            if not any(pb["weight"] == b["weight"] for pb in r["post"]["blocks"]):
                continue
            fell = match_fell(b, r["post"]["blocks"])
            sup = root_support_of(r["pre"], b, r["post"]["agent"])
            fall[sup][int(fell)] += 1
    rules = []
    # combine heavy across beyond_free (minimal rule)
    for front in ("none", "heavy", "light"):
        sub = Counter()
        for (f, bf), c in push.items():
            if f == front: sub.update(c)
        if len(sub) == 1:
            rules.append({"kind": "push", "when": {"front": front},
                          "then": next(iter(sub)), "support": int(sum(sub.values()))})
        elif front == "light":
            for bf in (True, False):
                c = push.get(("light", bf), Counter())
                if len(c) == 1:
                    rules.append({"kind": "push", "when": {"front": "light", "beyond_free": bf},
                                  "then": next(iter(c)), "support": int(sum(c.values()))})
    for tf, c in move.items():
        if len(c) == 1:
            rules.append({"kind": "move", "when": {"target_free": bool(tf)},
                          "then": next(iter(c)), "support": int(sum(c.values()))})
    for sup, c in fall.items():
        if len(c) == 1:
            rules.append({"kind": "fall", "when": {"support": sup},
                          "then": bool(next(iter(c))), "support": int(sum(c.values()))})
    for val, c in removed.items():
        if len(c) == 1:
            rules.append({"kind": "fall", "when": {"support_removed_by_push": bool(val)},
                          "then": bool(next(iter(c))), "support": int(sum(c.values()))})
    return rules


def predict_push(rules, front, beyond_free):
    for r in rules:
        if r["kind"] == "push" and r["when"].get("front") == front:
            if "beyond_free" in r["when"] and r["when"]["beyond_free"] != beyond_free:
                continue
            return r["then"]
    return None


def predict_fall(rules, sup, action_is_push=False):
    for r in rules:
        if r["kind"] == "fall" and r["when"].get("support") == sup:
            if "action_is_push" in r["when"] and r["when"]["action_is_push"] != action_is_push:
                continue
            return r["then"]
    return None


def predict_removed(rules):
    for r in rules:
        if r["kind"] == "fall" and "support_removed_by_push" in r["when"]:
            return r["then"]
    return None


def evaluate(rules, recs):
    push_ok = push_n = 0; fall_ok = fall_n = 0; rem_ok = rem_n = 0
    for r in recs:
        pre_b = {b["weight"]: b for b in r["pre"]["blocks"]}
        post_b = {b["weight"]: b for b in r["post"]["blocks"]}
        if r["action"] == 4:
            p = predict_push(rules, r["front"], r["beyond_free"])
            if p is not None:
                push_n += 1; push_ok += int(p == r["event"])
            if r["event"] == "pushed":
                d = DIRS[r["pre"]["facing"]]
                target = block_at(r["pre"], (r["pre"]["agent"][0] + d[0],
                                             r["pre"]["agent"][1] + d[1]))
                if target is not None:
                    for b in r["pre"]["blocks"]:
                        if b is target:
                            continue
                        if target in support_chain(r["pre"], b):
                            p = predict_removed(rules)
                            if p is not None:
                                rem_n += 1
                                fell = match_fell(b, r["post"]["blocks"])
                                rem_ok += int(p == fell)
            continue
        for b in r["pre"]["blocks"]:
            if not any(pb["weight"] == b["weight"] for pb in r["post"]["blocks"]):
                continue
            p = predict_fall(rules, root_support_of(r["pre"], b, r["post"]["agent"]))
            if p is not None:
                fall_n += 1
                fall_ok += int(p == match_fell(b, r["post"]["blocks"]))
    return {"push": {"n": push_n, "acc": round(push_ok / push_n, 3) if push_n else None},
            "fall": {"n": fall_n, "acc": round(fall_ok / fall_n, 3) if fall_n else None},
            "support_removed": {"n": rem_n, "acc": round(rem_ok / rem_n, 3) if rem_n else None}}


def interventions(rules):
    out = {}
    def run(name, agent, facing, blocks, action=4):
        f = RealRuleFieldV0(seed=1)
        f.set_state(agent=agent, facing=facing, blocks=blocks)
        obs, _, _, info = f.step(action)
        pre = perceive(obs)  # post obs; event already tells actual
        out[name] = {"event": info["event"], "blocks": [b["pos"] for b in f.blocks],
                     "passed_actual": info["event"]}
        return info

    info = run("heavy_push", (4, 1), 3, [{"pos": (4, 2), "weight": "heavy"}])
    out["heavy_push"]["rule"] = predict_push(rules, "heavy", True)
    info = run("light_push_free", (4, 1), 3, [{"pos": (4, 2), "weight": "light"}])
    out["light_push_free"]["rule"] = predict_push(rules, "light", True)
    info = run("no_block", (4, 1), 3, [{"pos": (4, 4), "weight": "light"}])
    out["no_block"]["rule"] = predict_push(rules, "none", False)
    # fall/support checks: use post agent at (4,0), block at (1,4) -> support none
    f = RealRuleFieldV0(seed=1)
    f.set_state(agent=(4, 0), facing=0, blocks=[{"pos": (1, 4), "weight": "light"}])
    f._apply_gravity()
    out["unsupported_fall"] = {"block": f.blocks[0]["pos"],
                               "rule": predict_fall(rules, "none")}
    f.set_state(agent=(4, 0), facing=0,
                blocks=[{"pos": (4, 3), "weight": "heavy"}, {"pos": (2, 3), "weight": "light"}])
    f.step(0)  # non-push action; tower should remain stable
    out["stack_support"] = {"block": f.blocks[1]["pos"],
                            "rule": predict_fall(rules, "floor")}
    # compositional: push the lower light block out from under the upper one
    f = RealRuleFieldV0(seed=1)
    f.set_state(agent=(4, 0), facing=3,
                blocks=[{"pos": (4, 1), "weight": "light"}, {"pos": (3, 1), "weight": "light"}])
    _, _, _, info2 = f.step(4)
    out["push_support_removed"] = {"event": info2["event"],
                                   "blocks": [b["pos"] for b in f.blocks],
                                   "rule": predict_removed(rules)}
    return out


def main():
    env = RealRuleFieldV0(seed=20260710)
    train_random = collect(env, np.random.default_rng(20260710), 300)
    train_cur = collect_auto_curriculum(env, np.random.default_rng(20260711), 80)
    train = train_random + train_cur
    test = collect(RealRuleFieldV0(seed=20260720), np.random.default_rng(20260720), 40)
    test_cur = collect_auto_curriculum(RealRuleFieldV0(seed=20260721),
                                       np.random.default_rng(20260721), 40)
    rules = induce(train)
    out = {"note": "slow-loop rule induction v0 + targeted contact curriculum; hand-written pixel perception; feedback only; no model/training; not L1",
           "train_trajectories": len(train), "train_random": len(train_random),
           "train_curriculum": len(train_cur), "test_trajectories": len(test),
           "test_curriculum_trajectories": len(test_cur),
           "rules": rules, "test": evaluate(rules, test),
           "test_curriculum": evaluate(rules, test_cur),
           "interventions": interventions(rules)}
    open(os.path.join(HERE, "real_rule_summary_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
