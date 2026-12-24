# -*- coding: utf-8 -*-
"""RealRuleField v0: deterministic push / block / support / gravity micro-world.
Raw RGB observation; contact feedback comes from world events, not a reward table.
Rules:
- floor at row 5; blocks and agent occupy rows 0..4.
- light blocks can be pushed; heavy blocks cannot.
- a block with no support below (floor/other block/agent) falls until supported.
- block count is conserved; agent/block moves cannot overlap.
Smoke only: no model, no training, no labels in obs."""
import json, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS, COLS, CELL = 6, 5, 8
FLOOR = ROWS - 1
MAX_STEPS = 40
BG = (22, 24, 34)
FLOOR_COLOR = (80, 80, 95)
AGENT_COLOR = (245, 245, 245)
LIGHT_COLOR = (110, 180, 255)
HEAVY_COLOR = (225, 110, 45)
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


def draw_box(img, pos, color):
    r, c = pos
    y0 = r * CELL + 1; y1 = (r + 1) * CELL - 1
    x0 = c * CELL + 1; x1 = (c + 1) * CELL - 1
    img[y0:y1, x0:x1] = color


class RealRuleFieldV0:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.max_steps = MAX_STEPS
        self.reset()

    def set_state(self, agent, facing, blocks):
        self.agent = tuple(agent); self.facing = int(facing)
        self.blocks = [{"pos": tuple(b["pos"]), "weight": b["weight"]} for b in blocks]
        self.t = 0
        self.last_event = "set"

    def reset(self):
        self.t = 0; self.facing = 0; self.last_event = "reset"
        cells = [(r, c) for r in range(FLOOR) for c in range(COLS)]
        self.rng.shuffle(cells)
        self.agent = cells[0]
        self.blocks = [
            {"pos": cells[1], "weight": "light"},
            {"pos": cells[2], "weight": "heavy"},
        ]
        self._apply_gravity()
        return self.obs(), self.info()

    def _block_at(self, pos, ignore=None):
        for b in self.blocks:
            if b is ignore:
                continue
            if b["pos"] == pos:
                return b
        return None

    def _apply_gravity(self):
        moved = False
        changed = True
        while changed:
            changed = False
            for b in sorted(self.blocks, key=lambda x: -x["pos"][0]):
                r, c = b["pos"]
                nr = r + 1
                if nr >= FLOOR:
                    continue
                if (nr, c) == self.agent or self._block_at((nr, c), ignore=b):
                    continue
                b["pos"] = (nr, c)
                changed = True; moved = True
        return moved

    def obs(self):
        img = np.zeros((ROWS * CELL, COLS * CELL, 3), dtype=np.uint8)
        img[:] = BG
        img[FLOOR * CELL:(FLOOR + 1) * CELL, :, :] = FLOOR_COLOR
        for b in self.blocks:
            draw_box(img, b["pos"], LIGHT_COLOR if b["weight"] == "light" else HEAVY_COLOR)
        draw_box(img, self.agent, AGENT_COLOR)
        # facing notch: tiny dark mark on the facing side
        r, c = self.agent
        cy = r * CELL + CELL // 2; cx = c * CELL + CELL // 2
        d = DIRS[self.facing]
        if d == (-1, 0): img[r * CELL + 1:r * CELL + 3, c * CELL + 3:c * CELL + 6] = BG
        elif d == (1, 0): img[(r + 1) * CELL - 3:(r + 1) * CELL - 1, c * CELL + 3:c * CELL + 6] = BG
        elif d == (0, -1): img[r * CELL + 3:r * CELL + 6, c * CELL + 1:c * CELL + 3] = BG
        else: img[r * CELL + 3:r * CELL + 6, (c + 1) * CELL - 3:(c + 1) * CELL - 1] = BG
        return img

    def info(self):
        return {"t": self.t, "agent": self.agent, "facing": self.facing,
                "blocks": [{"pos": b["pos"], "weight": b["weight"]} for b in self.blocks],
                "block_count": len(self.blocks), "last_event": self.last_event}

    def step(self, action):
        self.t += 1
        event = "none"
        if action in (0, 1, 2, 3):
            self.facing = action
            d = DIRS[action]
            nr, nc = self.agent[0] + d[0], self.agent[1] + d[1]
            if 0 <= nr < FLOOR and 0 <= nc < COLS and self._block_at((nr, nc)) is None:
                self.agent = (nr, nc); event = "moved"
            else:
                event = "blocked"
        elif action == 4:
            d = DIRS[self.facing]
            ar, ac = self.agent[0] + d[0], self.agent[1] + d[1]
            b = self._block_at((ar, ac))
            if b is None:
                event = "no_block"
            elif b["weight"] == "heavy":
                event = "blocked_heavy"
            else:
                br, bc = b["pos"][0] + d[0], b["pos"][1] + d[1]
                if not (0 <= br < FLOOR and 0 <= bc < COLS) or self._block_at((br, bc), ignore=b) or (br, bc) == self.agent:
                    event = "blocked"
                else:
                    b["pos"] = (br, bc); event = "pushed"
        else:
            raise ValueError("action must be 0..4")
        fell = self._apply_gravity()
        if fell:
            event += "+fall"
        self.last_event = event
        done = self.t >= self.max_steps
        info = self.info(); info["event"] = event; info["fell"] = bool(fell)
        return self.obs(), 0.0, done, info


def rule_checks():
    results = {}

    # 1) heavy cannot be pushed
    f = RealRuleFieldV0(seed=1)
    f.set_state(agent=(4, 1), facing=3, blocks=[{"pos": (4, 2), "weight": "heavy"}])
    _, _, _, info = f.step(4)
    results["heavy_push"] = {"agent": f.agent, "block": f.blocks[0]["pos"],
                             "event": info["event"], "pass": f.blocks[0]["pos"] == (4, 2)
                             and info["event"] == "blocked_heavy"}

    # 2) light can be pushed on the floor
    f.set_state(agent=(4, 1), facing=3, blocks=[{"pos": (4, 2), "weight": "light"}])
    _, _, _, info = f.step(4)
    results["light_push"] = {"agent": f.agent, "block": f.blocks[0]["pos"],
                             "event": info["event"], "pass": f.blocks[0]["pos"] == (4, 3)
                             and info["event"] == "pushed"}

    # 3) unsupported block falls to the floor
    f.set_state(agent=(4, 0), facing=0, blocks=[{"pos": (1, 4), "weight": "light"}])
    fell = f._apply_gravity()
    results["unsupported_fall"] = {"block": f.blocks[0]["pos"], "fell": fell,
                                   "pass": f.blocks[0]["pos"] == (4, 4)}

    # 4) stack support: lower block stops upper block
    f.set_state(agent=(4, 0), facing=0,
                blocks=[{"pos": (4, 3), "weight": "heavy"}, {"pos": (2, 3), "weight": "light"}])
    fell = f._apply_gravity()
    results["stack_support"] = {"blocks": [b["pos"] for b in f.blocks], "fell": fell,
                                "pass": sorted(b["pos"] for b in f.blocks) == [(3, 3), (4, 3)]}

    # 5) agent supports a block; moving away lets it fall
    f.set_state(agent=(4, 2), facing=3, blocks=[{"pos": (3, 2), "weight": "light"}])
    f._apply_gravity()
    stayed = f.blocks[0]["pos"] == (3, 2)
    f.set_state(agent=(4, 3), facing=0, blocks=[{"pos": (3, 2), "weight": "light"}])
    f._apply_gravity()
    results["agent_support"] = {"stayed_when_supported": stayed, "after_leave": f.blocks[0]["pos"],
                                "pass": stayed and f.blocks[0]["pos"] == (4, 2)}

    # 6) block count conserved across a random trajectory
    f = RealRuleFieldV0(seed=2); n0 = len(f.blocks)
    rng = np.random.default_rng(2); bad = False
    for _ in range(40):
        obs, _, done, info = f.step(int(rng.integers(5)))
        bad = bad or (len(f.blocks) != n0)
        if done: break
    results["count_conserved"] = {"n0": n0, "n1": len(f.blocks), "pass": not bad}
    return results


def smoke():
    frames = os.path.join(HERE, "real_rule_field_frames"); os.makedirs(frames, exist_ok=True)
    rng = np.random.default_rng(20260706)
    events = {}; rows = []
    f = RealRuleFieldV0(seed=20260706)
    Image.fromarray(f.reset()[0]).save(os.path.join(frames, "start.png"))
    for ep in range(20):
        obs, info = f.reset(); done = False; steps = 0
        while not done and steps < MAX_STEPS:
            obs, r, done, info = f.step(int(rng.integers(5)))
            ev = info["event"]; events[ev] = events.get(ev, 0) + 1
            steps += 1
        rows.append({"steps": steps, "end_event": info["last_event"]})
        if ep == 0:
            Image.fromarray(obs).save(os.path.join(frames, "end.png"))
    out = {"env": "RealRuleFieldV0",
           "obs_shape": list(RealRuleFieldV0().obs().shape),
           "actions": ["up", "down", "left", "right", "push"],
           "max_steps": MAX_STEPS,
           "note": "real-rule micro-world smoke only; no model/training; no labels in obs",
           "rule_checks": rule_checks(),
           "random_20_events": events, "rows": rows}
    open(os.path.join(HERE, "real_rule_field_v0_smoke.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    smoke()
