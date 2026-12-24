# -*- coding: utf-8 -*-
"""Image interaction rule field v1 (相元可得性 first conformance candidate).
Raw 32x32 RGB observations; the agent can occlude/reveal/move/recolor a shape;
feedback is the world event; state can be saved/restored for counterfactual
replay. This is a field + interaction cross-section, NOT a trained rule model.
"""
import json, os, copy
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = ("circle", "square", "triangle")
COLORS = [(220, 40, 40), (40, 190, 70), (50, 80, 220), (230, 200, 30)]
SIZE = 32


class ImageInteractionField:
    """Actions: 0 reveal, 1 occlude, 2 move-right, 3 move-down, 4 recolor."""
    actions = ("reveal", "occlude", "move_right", "move_down", "recolor")

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.shape = 0; self.color = 0; self.r = 4; self.c = 3; self.occluded = False
        self.last_event = "reset"; self.t = 0

    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    def restore(self, snap):
        self.__dict__.clear(); self.__dict__.update(copy.deepcopy(snap))

    def obs(self):
        im = Image.new("RGB", (SIZE, SIZE), (12, 14, 22))
        d = ImageDraw.Draw(im)
        x, y = self.c * 4, self.r * 4
        col = COLORS[self.color]
        s = SHAPES[self.shape]
        if s == "circle": d.ellipse([x, y, x + 12, y + 12], fill=col)
        elif s == "square": d.rectangle([x, y, x + 12, y + 12], fill=col)
        else: d.polygon([(x + 6, y), (x, y + 12), (x + 12, y + 12)], fill=col)
        if self.occluded:
            d.rectangle([x, y, x + 12, y + 12], fill=(80, 80, 80))
        return np.asarray(im, dtype=np.uint8)

    def step(self, action):
        self.t += 1
        old = (self.shape, self.color, self.r, self.c, self.occluded)
        if action == 0:
            self.occluded = False; event = "revealed" if old[4] else "no_change"
        elif action == 1:
            self.occluded = True; event = "occluded" if not old[4] else "no_change"
        elif action == 2:
            if self.c < 4: self.c += 1; event = "moved"
            else: event = "edge_blocked"
        elif action == 3:
            if self.r < 4: self.r += 1; event = "moved"
            else: event = "edge_blocked"
        elif action == 4:
            self.color = (self.color + 1) % len(COLORS); event = "recolored"
        else:
            raise ValueError("action 0..4")
        self.last_event = event
        return self.obs(), event, self.info()

    def info(self):
        return {"shape": SHAPES[self.shape], "color": COLORS[self.color],
                "pos": [self.r, self.c], "occluded": self.occluded,
                "event": self.last_event, "t": self.t}

    def counterfactual(self, action_a, action_b):
        snap = self.snapshot()
        oa, ea, _ = self.step(action_a)
        self.restore(snap)
        ob, eb, _ = self.step(action_b)
        self.restore(snap)
        return {"a": {"event": ea, "obs": oa.tolist()}, "b": {"event": eb, "obs": ob.tolist()}}


def _visible_pixels(obs):
    return int(np.any(obs != np.array([12, 14, 22], dtype=np.uint8), axis=-1).sum())


def check():
    f = ImageInteractionField(seed=1)
    rows = []
    o, e, _ = f.step(1); rows.append(("occlude", e, o))
    o, e, _ = f.step(0); rows.append(("reveal", e, o))
    # color invariance of shape identity (not yet a trained model; field property)
    shape0 = f.shape; o, e, _ = f.step(4)
    color_inv = (f.shape == shape0 and e == "recolored")
    o, e, _ = f.step(2); move_ok = (f.c == 4 and e == "moved")
    # occlude/reveal counterfactual replay
    snap = f.snapshot()
    f.restore(snap); o1, e1, _ = f.step(1)
    f.restore(snap); o2, e2, _ = f.step(0)
    f.restore(snap)
    cf = (e1 == "occluded" and e2 == "no_change" and not np.array_equal(o1, o2))
    # determinism + snapshot restore exact
    f.restore(snap); a = f.snapshot(); f.step(3); f.restore(a)
    exact = all(f.__dict__.get(k) == a.get(k) for k in
                ("shape", "color", "r", "c", "occluded", "last_event", "t"))
    res = {
        "note": "image interaction field v1: raw RGB, actions, world feedback, snapshot/restore, counterfactual replay; FIELD ONLY, not trained/相元",
        "actions": list(ImageInteractionField.actions),
        "checks": {
            "occlude_event": rows[0][1] == "occluded",
            "reveal_event": rows[1][1] == "revealed",
            "recolor_shape_invariant": bool(color_inv),
            "move_feedback": bool(move_ok),
            "counterfactual_differs": bool(cf),
            "snapshot_restore_exact": bool(exact),
        },
        "all_checks": bool(rows[0][1] == "occluded" and rows[1][1] == "revealed" and color_inv
                           and move_ok and cf and exact),
    }
    open(os.path.join(HERE, "image_interaction_field_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    check()
