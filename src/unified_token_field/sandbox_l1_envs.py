# -*- coding: utf-8 -*-
"""L1 single-factor sandbox environments (smoke only; no model/training yet):
- ColorSandboxEnv: choose the object whose color matches the goal strip.
  No color labels in obs; color in info only for eval.
- PositionSandboxEnv: move to the marked goal cell. Position is the factor;
  no coordinate labels in obs; goal position in info only for eval.
Both use the same 5x5 visual grammar and raw 48x40x3 RGB observations.
"""
import json, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 8
GRID = 5
MAX_STEPS = 40
BG = (25, 25, 35)
AGENT = (255, 255, 255)
GOAL_STRIP = (240, 230, 120)
COLORS = [(220, 40, 40), (40, 190, 70), (50, 90, 230)]
GOAL_CELL = (240, 210, 60)


def base_img():
    img = np.zeros(((GRID + 1) * CELL, GRID * CELL, 3), dtype=np.uint8)
    img[:] = BG
    img[:CELL, :, :] = (35, 35, 45)
    return img


def put_box(img, pos, color):
    r, c = pos
    y0 = (r + 1) * CELL + 1; y1 = (r + 2) * CELL - 1
    x0 = c * CELL + 1; x1 = (c + 1) * CELL - 1
    img[y0:y1, x0:x1] = color


def put_agent(img, pos):
    r, c = pos
    y0 = (r + 1) * CELL + 1; y1 = (r + 2) * CELL - 1
    x0 = c * CELL + 1; x1 = (c + 1) * CELL - 1
    img[y0:y1, x0:x1] = AGENT
    cy = (y0 + y1) // 2; cx = (x0 + x1) // 2
    img[cy - 1:cy + 1, x0:x1] = BG
    img[y0:y1, cx - 1:cx + 1] = BG


class ColorSandboxEnv:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = GRID; self.max_steps = MAX_STEPS
        self.reset()

    def _free_cells(self, used):
        return [(r, c) for r in range(self.n) for c in range(self.n) if (r, c) not in used]

    def reset(self):
        self.t = 0
        cells = [(r, c) for r in range(self.n) for c in range(self.n)]
        self.rng.shuffle(cells)
        self.agent = cells[0]
        self.goal_color = int(self.rng.integers(len(COLORS)))
        other = int(self.rng.choice([i for i in range(len(COLORS)) if i != self.goal_color]))
        self.objects = [{"pos": cells[1], "color": self.goal_color, "correct": True},
                        {"pos": cells[2], "color": other, "correct": False}]
        return self.obs(), self.info()

    def obs(self):
        img = base_img()
        img[:CELL, :, :] = GOAL_STRIP
        img[CELL // 2 - 1:CELL // 2 + 1, :, :] = COLORS[self.goal_color]
        for o in self.objects:
            put_box(img, o["pos"], COLORS[o["color"]])
        put_agent(img, self.agent)
        return img

    def info(self):
        tgt = [o for o in self.objects if o["correct"]][0]
        return {"t": self.t, "agent": self.agent, "target_pos": tgt["pos"],
                "target_color": int(tgt["color"]), "goal_color": self.goal_color}

    def step(self, action):
        self.t += 1
        reward = -0.01; done = False; success = False
        if action == 4:
            here = [o for o in self.objects if o["pos"] == self.agent]
            success = bool(here and here[0]["correct"])
            reward = 1.0 if success else -0.25
            done = True
        else:
            r, c = self.agent
            if action == 0: r -= 1
            elif action == 1: r += 1
            elif action == 2: c -= 1
            elif action == 3: c += 1
            else: raise ValueError("bad action")
            self.agent = (max(0, min(self.n - 1, r)), max(0, min(self.n - 1, c)))
        if self.t >= self.max_steps:
            done = True
        info = self.info(); info["success"] = success
        return self.obs(), float(reward), bool(done), info


class ColorSandboxEnvV2(ColorSandboxEnv):
    """Fix: wrong/empty pick is a penalty but NOT terminal; only correct pick ends.
    Old ColorSandboxEnv (terminal wrong pick) is kept for the old negative result."""
    def step(self, action):
        self.t += 1
        reward = -0.01; done = False; success = False
        if action == 4:
            here = [o for o in self.objects if o["pos"] == self.agent]
            success = bool(here and here[0]["correct"])
            if success:
                reward = 1.0; done = True
            elif here:
                reward = -0.25          # wrong object: penalty, continue
            else:
                reward = -0.05          # empty pick: continue
        else:
            r, c = self.agent
            if action == 0: r -= 1
            elif action == 1: r += 1
            elif action == 2: c -= 1
            elif action == 3: c += 1
            else: raise ValueError("bad action")
            self.agent = (max(0, min(self.n - 1, r)), max(0, min(self.n - 1, c)))
        if self.t >= self.max_steps:
            done = True
        info = self.info(); info["success"] = success
        return self.obs(), float(reward), bool(done), info


class PositionSandboxEnv:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = GRID; self.max_steps = MAX_STEPS
        self.reset()

    def reset(self):
        self.t = 0
        cells = [(r, c) for r in range(self.n) for c in range(self.n)]
        self.rng.shuffle(cells)
        self.agent = cells[0]
        self.goal_pos = cells[1]
        return self.obs(), self.info()

    def obs(self):
        img = base_img()
        # top strip: neutral; goal cell is a yellow marker in the world
        img[:CELL, :, :] = GOAL_STRIP
        put_box(img, self.goal_pos, GOAL_CELL)
        put_agent(img, self.agent)
        return img

    def info(self):
        return {"t": self.t, "agent": self.agent, "goal_pos": self.goal_pos}

    def step(self, action):
        self.t += 1
        r, c = self.agent
        if action == 0: r -= 1
        elif action == 1: r += 1
        elif action == 2: c -= 1
        elif action == 3: c += 1
        else: raise ValueError("bad action")
        self.agent = (max(0, min(self.n - 1, r)), max(0, min(self.n - 1, c)))
        success = (self.agent == self.goal_pos)
        reward = 1.0 if success else -0.01
        done = bool(success or self.t >= self.max_steps)
        info = self.info(); info["success"] = success
        return self.obs(), float(reward), done, info


def smoke():
    rng = np.random.default_rng(20260703)
    frames = os.path.join(HERE, "sandbox_l1_frames"); os.makedirs(frames, exist_ok=True)
    out = {"note": "L1 sandbox smoke only; random policy; no model/training; no labels in obs",
           "envs": {}}

    env = ColorSandboxEnv(seed=20260703)
    succ = 0; rows = []
    for ep in range(20):
        env.reset(); done = False; steps = 0; s = False
        while not done and steps < MAX_STEPS:
            a = 4 if rng.random() < 0.15 else int(rng.integers(4))
            obs, r, done, info = env.step(a)
            s = s or bool(info.get("success", False)); steps += 1
        succ += int(s); rows.append({"steps": steps, "success": s})
        if ep == 0:
            Image.fromarray(env.obs()).save(os.path.join(frames, "color.png"))
    out["envs"]["color"] = {"obs_shape": list(env.obs().shape),
                            "actions": ["up", "down", "left", "right", "pick"],
                            "random_policy_success": succ, "rows": rows}

    env = PositionSandboxEnv(seed=20260703)
    succ = 0; rows = []
    for ep in range(20):
        env.reset(); done = False; steps = 0; s = False
        while not done and steps < MAX_STEPS:
            obs, r, done, info = env.step(int(rng.integers(4)))
            s = s or bool(info.get("success", False)); steps += 1
        succ += int(s); rows.append({"steps": steps, "success": s})
        if ep == 0:
            Image.fromarray(env.obs()).save(os.path.join(frames, "position.png"))
    out["envs"]["position"] = {"obs_shape": list(env.obs().shape),
                               "actions": ["up", "down", "left", "right"],
                               "random_policy_success": succ, "rows": rows}

    open(os.path.join(HERE, "sandbox_l1_smoke.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"note": out["note"], "envs": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                                                      for k, v in out["envs"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    smoke()
