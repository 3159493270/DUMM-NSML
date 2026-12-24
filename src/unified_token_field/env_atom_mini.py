# -*- coding: utf-8 -*-
"""Minimal 5x5 grid environment for environment-feedback atom learning smoke test.
Raw observation is an RGB image (no labels). Actions: 0 up, 1 down, 2 left,
3 right, 4 pick. Reward only from task outcome; not from labels.
This file is only the environment + random-policy smoke test; no model/training yet."""
import json, os, sys, time
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 8
GRID = 5
MAX_STEPS = 40

# RGB palette (roughly red / green / blue); no semantic labels passed to model
COLORS = [(220, 40, 40), (40, 190, 70), (50, 90, 230)]
GOAL_STRIP = (240, 230, 120)
AGENT_COLOR = (255, 255, 255)
BACKGROUND = (25, 25, 35)


class MiniAtomEnv:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = GRID
        self.max_steps = MAX_STEPS
        self.t = 0
        self.agent = None
        self.goal_color = None
        self.objects = []
        self.reset()

    def _free_cells(self):
        used = {self.agent}
        return [(r, c) for r in range(self.n) for c in range(self.n)
                if (r, c) not in used and (r, c) not in [o["pos"] for o in self.objects]]

    def reset(self):
        self.t = 0
        self.agent = (int(self.rng.integers(self.n)), int(self.rng.integers(self.n)))
        self.goal_color = int(self.rng.integers(len(COLORS)))
        self.objects = []
        cells = self._free_cells()
        self.rng.shuffle(cells)
        # one correct-color object and one distractor of a different color
        other = int(self.rng.choice([i for i in range(len(COLORS)) if i != self.goal_color]))
        self.objects = [{"pos": cells[0], "color": self.goal_color, "correct": True},
                        {"pos": cells[1], "color": other, "correct": False}]
        return self.obs(), self.info()

    def _put(self, img, pos, color, margin=1, agent=False):
        r, c = pos
        y0 = (r + 1) * CELL + margin
        x0 = c * CELL + margin
        y1 = (r + 2) * CELL - margin
        x1 = (c + 1) * CELL - margin
        if agent:
            img[y0:y1, x0:x1] = color
            cy = (y0 + y1) // 2; cx = (x0 + x1) // 2
            img[cy - 1:cy + 1, x0:x1] = BACKGROUND
            img[y0:y1, cx - 1:cx + 1] = BACKGROUND
        else:
            img[y0:y1, x0:x1] = color

    def obs(self):
        # top row = goal color strip, below = 5x5 world; raw RGB, no labels
        img = np.zeros(( (self.n + 1) * CELL, self.n * CELL, 3), dtype=np.uint8)
        img[:] = BACKGROUND
        img[:CELL, :, :] = GOAL_STRIP
        for o in self.objects:
            self._put(img, o["pos"], COLORS[o["color"]], agent=False)
        self._put(img, self.agent, AGENT_COLOR, agent=True)
        return img

    def info(self):
        correct = [o for o in self.objects if o["correct"]][0]
        return {"t": self.t, "agent": self.agent, "target_pos": correct["pos"],
                "target_color": int(correct["color"]), "goal_color": self.goal_color}

    def step(self, action):
        self.t += 1
        reward = -0.01
        done = False
        success = False
        if action == 4:
            here = [o for o in self.objects if o["pos"] == self.agent]
            if here:
                success = bool(here[0]["correct"])
                reward = 1.0 if success else -0.25
            else:
                reward = -0.05
            done = True
        else:
            r, c = self.agent
            if action == 0: r -= 1
            elif action == 1: r += 1
            elif action == 2: c -= 1
            elif action == 3: c += 1
            else: raise ValueError("bad action %r" % action)
            self.agent = (max(0, min(self.n - 1, r)), max(0, min(self.n - 1, c)))
        if self.t >= self.max_steps:
            done = True
        info = self.info(); info["success"] = success
        return self.obs(), float(reward), bool(done), info


def smoke():
    env = MiniAtomEnv(seed=20260701)
    rng = np.random.default_rng(20260701)
    frames_dir = os.path.join(HERE, "env_atom_mini_frames")
    os.makedirs(frames_dir, exist_ok=True)
    rows = []
    successes = 0
    for ep in range(20):
        obs, info = env.reset()
        ep_r = 0.0; done = False; steps = 0
        while not done and steps < MAX_STEPS:
            a = int(rng.integers(5))
            obs, r, done, info = env.step(a)
            ep_r += r; steps += 1
        successes += int(info.get("success", False))
        rows.append({"ep": ep, "steps": steps, "reward": round(ep_r, 4),
                     "success": bool(info.get("success", False)), "obs_shape": list(obs.shape)})
        if ep == 0:
            Image.fromarray(env.reset()[0]).save(os.path.join(frames_dir, "reset.png"))
            Image.fromarray(env.obs()).save(os.path.join(frames_dir, "end.png"))
    res = {"env": "MiniAtomEnv 5x5", "obs_shape": list(env.reset()[0].shape),
           "actions": ["up", "down", "left", "right", "pick"],
           "max_steps": MAX_STEPS, "episodes": 20,
           "random_policy_success": successes,
           "mean_reward": round(float(np.mean([x["reward"] for x in rows])), 4),
           "rows": rows, "note": "environment smoke only; random policy; no model/training; not L1/paper"}
    open(os.path.join(HERE, "env_atom_mini_smoke.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    smoke()
