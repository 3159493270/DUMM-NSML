# -*- coding: utf-8 -*-
"""L0 sandbox environments (smoke only; no model/training):
- SelfActionEnv: agent's own hand moves in a fixed world; observation changes
  because of the action (self-action contingency).
- ObjectPermanenceEnv: object is occluded and later revealed; pick at its
  position for reward (object permanence / memory).
Observations are raw RGB images; labels/latents are only in info for eval."""
import json, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 8
GRID = 5
MAX_STEPS = 40
BACKGROUND = (25, 25, 35)
AGENT = (255, 255, 255)
LANDMARK_COLORS = [(180, 70, 70), (70, 150, 90), (70, 90, 180)]
OBJECT_COLORS = [(230, 50, 50), (50, 200, 80), (60, 100, 240)]
COVER = (90, 90, 100)


def draw_image(landmarks=None, agent=None, obj_pos=None, obj_color=None, hide_obj=False):
    img = np.zeros(((GRID + 1) * CELL, GRID * CELL, 3), dtype=np.uint8)
    img[:] = BACKGROUND
    # top strip is a neutral landmark-free reference band
    img[:CELL, :, :] = (40, 40, 50)

    def box(pos, color):
        r, c = pos
        y0 = (r + 1) * CELL + 1; y1 = (r + 2) * CELL - 1
        x0 = c * CELL + 1; x1 = (c + 1) * CELL - 1
        img[y0:y1, x0:x1] = color

    if landmarks:
        for p, col in landmarks:
            box(p, col)
    if obj_pos is not None:
        if hide_obj:
            box(obj_pos, COVER)
        else:
            box(obj_pos, obj_color)
    if agent is not None:
        box(agent, AGENT)
        r, c = agent
        y0 = (r + 1) * CELL + 1; y1 = (r + 2) * CELL - 1
        x0 = c * CELL + 1; x1 = (c + 1) * CELL - 1
        cy = (y0 + y1) // 2; cx = (x0 + x1) // 2
        img[cy - 1:cy + 1, x0:x1] = BACKGROUND
        img[y0:y1, cx - 1:cx + 1] = BACKGROUND
    return img


class SelfActionEnv:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = GRID; self.max_steps = MAX_STEPS
        self.reset()

    def reset(self):
        self.t = 0
        cells = [(r, c) for r in range(self.n) for c in range(self.n)]
        self.rng.shuffle(cells)
        self.landmarks = [(cells[i], LANDMARK_COLORS[i % len(LANDMARK_COLORS)]) for i in range(3)]
        self.agent = cells[3]
        return self.obs(), self.info()

    def obs(self):
        return draw_image(landmarks=self.landmarks, agent=self.agent)

    def info(self):
        return {"t": self.t, "agent": self.agent, "landmarks": [p for p, _ in self.landmarks]}

    def step(self, action):
        old = self.obs()
        self.t += 1
        r, c = self.agent
        if action == 0: r -= 1
        elif action == 1: r += 1
        elif action == 2: c -= 1
        elif action == 3: c += 1
        else: raise ValueError("SelfActionEnv action must be 0..3")
        self.agent = (max(0, min(self.n - 1, r)), max(0, min(self.n - 1, c)))
        new = self.obs()
        info = self.info(); info["self_effect"] = bool(np.any(old != new))
        return new, 0.0, self.t >= self.max_steps, info


class ObjectPermanenceEnv:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = GRID; self.max_steps = MAX_STEPS
        self.reset()

    def reset(self):
        self.t = 0
        cells = [(r, c) for r in range(self.n) for c in range(self.n)]
        self.rng.shuffle(cells)
        self.agent = cells[0]
        self.obj_pos = cells[1]
        self.obj_color = OBJECT_COLORS[int(self.rng.integers(len(OBJECT_COLORS)))]
        self.visible = True
        return self.obs(), self.info()

    def _visible(self):
        # hidden window: steps 5..14 (t is number of steps already taken)
        return not (5 <= self.t < 15)

    def obs(self):
        return draw_image(agent=self.agent, obj_pos=self.obj_pos,
                          obj_color=self.obj_color, hide_obj=not self._visible())

    def info(self):
        return {"t": self.t, "agent": self.agent, "object_pos": self.obj_pos,
                "visible": self._visible(), "obj_color": int(np.argmax(
                    [self.obj_color == c for c in OBJECT_COLORS]))}

    def step(self, action):
        self.t += 1
        reward = -0.01
        done = False
        success = False
        if action == 4:
            success = (self.agent == self.obj_pos)
            reward = 1.0 if success else -0.25
            done = True
        else:
            r, c = self.agent
            if action == 0: r -= 1
            elif action == 1: r += 1
            elif action == 2: c -= 1
            elif action == 3: c += 1
            else: raise ValueError("ObjectPermanenceEnv action must be 0..4")
            self.agent = (max(0, min(self.n - 1, r)), max(0, min(self.n - 1, c)))
        if self.t >= self.max_steps:
            done = True
        info = self.info(); info["success"] = success
        return self.obs(), float(reward), bool(done), info


def smoke():
    rng = np.random.default_rng(20260702)
    frames = os.path.join(HERE, "sandbox_l0_frames"); os.makedirs(frames, exist_ok=True)
    out = {"note": "L0 sandbox smoke only; random policy; no model/training; no labels in obs",
           "envs": {}}

    env = SelfActionEnv(seed=20260702)
    rows = []
    for ep in range(20):
        obs, info = env.reset(); done = False; steps = 0; eff = 0
        while not done and steps < MAX_STEPS:
            obs, r, done, info = env.step(int(rng.integers(4)))
            eff += int(info.get("self_effect", False)); steps += 1
        rows.append({"steps": steps, "self_effect_rate": round(eff / max(1, steps), 3),
                     "obs_shape": list(obs.shape)})
        if ep == 0:
            Image.fromarray(env.reset()[0]).save(os.path.join(frames, "self_action.png"))
    out["envs"]["self_action"] = {
        "obs_shape": list(env.reset()[0].shape), "actions": ["up", "down", "left", "right"],
        "random_effect_rate_mean": round(float(np.mean([r["self_effect_rate"] for r in rows])), 4),
        "rows": rows}

    env = ObjectPermanenceEnv(seed=20260702)
    rows = []; hidden_seen = 0; success = 0
    for ep in range(20):
        obs, info = env.reset(); done = False; steps = 0; seen_hidden = False; succ = False
        while not done and steps < MAX_STEPS:
            # random policy; occasionally try pick
            a = 4 if rng.random() < 0.15 else int(rng.integers(4))
            obs, r, done, info = env.step(a)
            seen_hidden = seen_hidden or not info["visible"]
            succ = succ or bool(info.get("success", False)); steps += 1
        hidden_seen += int(seen_hidden); success += int(succ)
        rows.append({"steps": steps, "seen_hidden": seen_hidden, "success": succ})
        if ep == 0:
            Image.fromarray(env.reset()[0]).save(os.path.join(frames, "object_visible.png"))
            for _ in range(6): env.step(0)
            Image.fromarray(env.obs()).save(os.path.join(frames, "object_hidden.png"))
    out["envs"]["object_permanence"] = {
        "obs_shape": list(env.reset()[0].shape), "actions": ["up", "down", "left", "right", "pick"],
        "episodes_seen_hidden": hidden_seen, "random_policy_success": success, "rows": rows}

    open(os.path.join(HERE, "sandbox_l0_smoke.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "envs"}, ensure_ascii=False))
    for k, v in out["envs"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "rows"})


if __name__ == "__main__":
    smoke()
