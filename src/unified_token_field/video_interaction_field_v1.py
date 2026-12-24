# -*- coding: utf-8 -*-
"""Video interaction rule field v1 (相元可得性 conformance candidate).

Raw generated RGB frame sequences (32x32 uint8, no tokenization, no captions).
The agent can act on the video world:
    next_frame / cut / splice / move_object / freeze / occlude
World feedback is measured from the raw frame transition itself (frame delta,
object-colour centroid motion, cut discontinuity), not read from a label table.
World state (including the raw observation window) can be snapshotted /
restored and replayed counterfactually.

This is a field + interaction cross-section, NOT a trained model / NOT 相元.
"""
import copy
import json
import os

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
H = W = 32              # raw frame size (RGB)
OBJ = 6                 # moving square side in pixels
WIN = 3                 # raw frame-sequence observation window
CUT_DELTA = 12.0        # mean |frame diff| above which the world measures a cut
MOVE_X = 4              # object displacement per move_object
BG0, COL0 = (12, 14, 22), (220, 40, 40)     # shot 0: navy bg, red square
BG1, COL1 = (20, 26, 44), (50, 80, 220)     # shot 1: blue-grey bg, blue square
OCC = (80, 80, 80)      # occluder block colour

# Two deterministic shots; the first shot plays out, then the timeline cuts to
# the second shot (the world's own edit boundary).  (x, y) must stay in
# [0, 32-OBJ] = [0, 26] over n frames.
SHOTS = (
    {"bg": BG0, "col": COL0, "x0": 3, "y0": 14, "vx": 3, "vy": 0, "n": 8},
    {"bg": BG1, "col": COL1, "x0": 23, "y0": 6, "vx": -3, "vy": 2, "n": 8},
)


class VideoInteractionField:
    """Actions: 0 next_frame, 1 cut, 2 splice, 3 move_object, 4 freeze, 5 occlude.

    String names are also accepted.
    - next_frame: advance one frame inside the current shot (coherent motion).
      At the shot's last frame the next call crosses the edit boundary: the
      world switches shot and reports a measured "cut".
    - cut: hard edit now -> other shot from its frame 0.
    - splice: join the other clip at the current timeline position (other shot
      at next frame index).
    - move_object: shift the object +4 px; "edge_blocked" past the right edge.
    - freeze: toggle pause ("frozen" / "resumed"); next_frame while frozen is
      "still_frozen" and leaves the frame bit-identical.
    - occlude: toggle an occluder block over the object ("occluded" /
      "revealed"); time keeps running underneath while occluded.
    """

    actions = ("next_frame", "cut", "splice", "move_object", "freeze", "occlude")

    def __init__(self, seed=0):
        self.seed = int(seed)     # generation is deterministic; seed kept for API parity
        self.shot = 0
        self.idx = 0
        s = SHOTS[0]
        self.x, self.y = s["x0"], s["y0"]
        self.frozen = False
        self.occluded = False
        self.t = 0
        self.last_event = "reset"
        self.hist = [self._render()]          # raw frame window (list of uint8 arrays)
        c0 = self._centroid(self.hist[0])
        self.last_feedback = {
            "event": "reset", "frame_delta": 0.0, "motion_px": 0.0,
            "centroid_prev": c0, "centroid_cur": c0,
            "measured_continuity": False, "measured_cut": False,
        }

    # ---- world state helpers -------------------------------------------------
    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    def restore(self, snap):
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snap))

    def _push(self, frame):
        self.hist.append(frame)
        if len(self.hist) > WIN:
            self.hist.pop(0)

    # ---- observable: raw generated RGB frames, no tokens ---------------------
    def _render(self):
        s = SHOTS[self.shot]
        im = Image.new("RGB", (W, H), s["bg"])
        d = ImageDraw.Draw(im)
        d.rectangle([self.x, self.y, self.x + OBJ - 1, self.y + OBJ - 1],
                    fill=s["col"])
        if self.occluded:
            d.rectangle([max(0, self.x - 1), max(0, self.y - 1),
                         min(W - 1, self.x + OBJ), min(H - 1, self.y + OBJ)],
                        fill=OCC)
        return np.asarray(im, dtype=np.uint8)

    def _centroid(self, frame, shot=None):
        """Raw-pixel centroid of the current shot's object colour (None if hidden)."""
        col = np.array(SHOTS[self.shot if shot is None else shot]["col"],
                       dtype=np.uint8)
        m = np.all(frame == col, axis=-1)
        if not m.any():
            return None
        ys, xs = np.nonzero(m)
        return [float(xs.mean()), float(ys.mean())]

    def obs(self):
        """Raw frame-sequence window, uint8 RGB (WIN, H, W, 3).

        While fewer than WIN frames exist the earliest frame is repeated at the
        front so the observable always has a fixed shape.
        """
        pad = [self.hist[0]] * (WIN - len(self.hist))
        return np.stack(pad + self.hist, axis=0)

    # ---- action / world feedback --------------------------------------------
    def _action_name(self, action):
        if isinstance(action, str):
            if action not in self.actions:
                raise ValueError("unknown action: %r" % (action,))
            return action
        if isinstance(action, (int, np.integer)) and 0 <= int(action) < len(self.actions):
            return self.actions[int(action)]
        raise ValueError("action must be 0..%d or a name in %r"
                         % (len(self.actions) - 1, self.actions))

    def step(self, action):
        name = self._action_name(action)
        prev = self.hist[-1]
        prev_c = self._centroid(prev)
        self.t += 1

        if name == "next_frame":
            if self.frozen:
                event = "still_frozen"
            else:
                s = SHOTS[self.shot]
                if self.idx >= s["n"] - 1:
                    # playback crosses the edit boundary into the other shot
                    self.shot = 1 - self.shot
                    self.idx = 0
                    s = SHOTS[self.shot]
                    self.x, self.y = s["x0"], s["y0"]
                    event = "cut"
                else:
                    self.idx += 1
                    nx, ny = self.x + s["vx"], self.y + s["vy"]
                    if 0 <= nx <= W - OBJ and 0 <= ny <= H - OBJ:
                        self.x, self.y = nx, ny
                        event = "continuity"
                    else:
                        event = "edge_blocked"
        elif name == "cut":
            self.shot = 1 - self.shot
            self.idx = 0
            s = SHOTS[self.shot]
            self.x, self.y = s["x0"], s["y0"]
            event = "cut"
        elif name == "splice":
            self.shot = 1 - self.shot
            s = SHOTS[self.shot]
            self.idx = min(self.idx + 1, s["n"] - 1)
            self.x = s["x0"] + s["vx"] * self.idx
            self.y = s["y0"] + s["vy"] * self.idx
            event = "splice"
        elif name == "move_object":
            nx = self.x + MOVE_X
            if nx <= W - OBJ:
                self.x = nx
                event = "object_moved"
            else:
                event = "edge_blocked"
        elif name == "freeze":
            self.frozen = not self.frozen
            event = "frozen" if self.frozen else "resumed"
        else:  # occlude
            self.occluded = not self.occluded
            event = "occluded" if self.occluded else "revealed"

        frame = self._render()
        self._push(frame)
        cur_c = self._centroid(frame)
        delta = float(np.abs(frame.astype(np.int16) - prev.astype(np.int16)).mean())
        if event in ("cut", "splice"):
            motion = None      # scene change: centroid shift is not motion
        elif prev_c is not None and cur_c is not None:
            motion = float(np.hypot(cur_c[0] - prev_c[0], cur_c[1] - prev_c[1]))
        else:
            motion = 0.0
        self.last_feedback = {
            "event": event,
            "frame_delta": round(delta, 6),
            "motion_px": None if motion is None else round(motion, 6),
            "centroid_prev": prev_c,
            "centroid_cur": cur_c,
            "measured_continuity": bool(event == "continuity" and delta <= CUT_DELTA),
            "measured_cut": bool(delta > CUT_DELTA),
        }
        self.last_event = event
        return self.obs(), event, self.info()

    def info(self):
        return {
            "shot": self.shot,
            "frame_idx": self.idx,
            "pos": [self.x, self.y],
            "frozen": self.frozen,
            "occluded": self.occluded,
            "event": self.last_event,
            "t": self.t,
            "feedback": copy.deepcopy(self.last_feedback),
        }

    # ---- counterfactual replay ----------------------------------------------
    def counterfactual(self, action_a, action_b):
        snap = self.snapshot()
        oa, ea, _ = self.step(action_a)
        self.restore(snap)
        ob, eb, _ = self.step(action_b)
        self.restore(snap)
        return {
            "a": {"event": ea, "obs": oa.tolist()},
            "b": {"event": eb, "obs": ob.tolist()},
        }


# ---- check-only raw observation analysis (never fed back into the field) ----
def _seq_deltas(obs):
    """Mean |frame diff| between consecutive raw frames inside the window."""
    x = np.asarray(obs, dtype=np.int16)
    return [round(float(v), 6) for v in np.abs(np.diff(x, axis=0)).mean(axis=(1, 2, 3))]


def check():
    f = VideoInteractionField(seed=1)
    base = f.obs()
    snap0 = f.snapshot()

    # 1. raw frame-sequence observable: uint8 RGB (WIN,H,W,3), generated, no tokens
    raw_frame_sequence = bool(
        base.dtype == np.uint8
        and base.shape == (WIN, H, W, 3)
        and base.ndim == 4 and base.shape[-1] == 3
        and len(np.unique(base[-1].reshape(-1, 3), axis=0)) >= 2
        and int(base.min()) >= 0 and int(base.max()) <= 255
    )

    # 2. temporal continuity: 3x next_frame -> same shot, coherent +3 px motion,
    #    small frame delta; the two transitions inside the raw window agree.
    events_c, deltas_c, motions_c, cents_c = [], [], [], []
    for _ in range(3):
        o, e, info = f.step("next_frame")
        events_c.append(e)
        deltas_c.append(info["feedback"]["frame_delta"])
        motions_c.append(info["feedback"]["motion_px"])
        cents_c.append(info["feedback"]["centroid_cur"])
    raw_deltas = _seq_deltas(o)
    temporal_continuity = bool(
        events_c == ["continuity"] * 3
        and all(0.0 < d < 5.0 for d in deltas_c)
        and all(abs(m - 3.0) < 1e-6 for m in motions_c)
        and all(abs(cents_c[k][0] - (5.5 + 3.0 * (k + 1))) < 1e-6 for k in range(3))
        and all(abs(c[1] - 16.5) < 1e-6 for c in cents_c)
        and all(0.0 < d < 5.0 for d in raw_deltas)
        and abs(raw_deltas[0] - raw_deltas[1]) < 1e-9
    )

    # 3. cut event: hard edits produce a measured discontinuity, then continuity
    #    resumes in the new shot; playback also cuts at its own edit boundary.
    snap_cut = f.snapshot()                      # shot 0, idx 3, object at (12,14)
    o_cut, e_cut, i_cut = f.step("cut")
    d_cut = i_cut["feedback"]["frame_delta"]
    o_after, e_after, i_after = f.step("next_frame")
    f.restore(snap_cut)
    o_spl, e_spl, i_spl = f.step("splice")
    d_spl = i_spl["feedback"]["frame_delta"]
    f.restore(snap0)
    play_events, play_deltas, last_info = [], [], None
    for _ in range(8):                           # 7 in-shot frames, then boundary
        _, e, last_info = f.step("next_frame")
        play_events.append(e)
        play_deltas.append(last_info["feedback"]["frame_delta"])
    cut_on_boundary = bool(
        play_events == ["continuity"] * 7 + ["cut"]
        and last_info["shot"] == 1 and last_info["frame_idx"] == 0
        and play_deltas[-1] > CUT_DELTA
    )
    cut_event = bool(
        e_cut == "cut" and i_cut["shot"] == 1 and i_cut["frame_idx"] == 0
        and d_cut > CUT_DELTA and i_cut["feedback"]["measured_cut"]
        and d_cut > 3.0 * max(deltas_c)
        and e_after == "continuity" and i_after["feedback"]["measured_continuity"]
        and abs(i_after["feedback"]["motion_px"] - float(np.hypot(3.0, 2.0))) < 1e-5
        and e_spl == "splice" and i_spl["shot"] == 1 and i_spl["frame_idx"] == 4
        and d_spl > CUT_DELTA and i_spl["feedback"]["measured_cut"]
        and cut_on_boundary
    )

    # 4. occlusion: occluder covers the object in the raw frame; time keeps
    #    running underneath and the object reappears where the motion put it.
    f.restore(snap_cut)
    before_occ = f.obs()[-1]
    o_occ, e_occ, i_occ = f.step("occlude")
    occ_pixels = int(np.all(o_occ[-1] == np.array(OCC, dtype=np.uint8), axis=-1).sum())
    o_hid, e_hid, i_hid = f.step("next_frame")   # move while occluded
    o_rev, e_rev, i_rev = f.step("occlude")      # reveal
    occlusion = bool(
        e_occ == "occluded" and i_occ["occluded"]
        and i_occ["feedback"]["centroid_cur"] is None
        and occ_pixels == (OBJ + 2) * (OBJ + 2)
        and not np.array_equal(before_occ, o_occ[-1])
        and e_hid == "continuity" and i_hid["feedback"]["centroid_cur"] is None
        and i_hid["frame_idx"] == i_occ["frame_idx"] + 1
        and e_rev == "revealed" and i_rev["feedback"]["centroid_cur"] is not None
        and abs(i_rev["feedback"]["centroid_cur"][0]
                - (i_occ["feedback"]["centroid_prev"][0] + 3.0)) < 1e-6
    )

    # 5. counterfactual replay from the identical snapshot:
    #    next_frame vs cut, and freeze vs next_frame vs move_object.
    f.restore(snap_cut)
    before_cf = f.obs()[-1]
    cf = f.counterfactual("next_frame", "cut")
    a_obs = np.asarray(cf["a"]["obs"], dtype=np.uint8)
    b_obs = np.asarray(cf["b"]["obs"], dtype=np.uint8)
    f.restore(snap_cut)
    o_fr, e_fr, i_fr = f.step("freeze")
    o_fr_next, e_fr_next, i_fr_next = f.step("next_frame")   # while frozen
    f.restore(snap_cut)
    o_mv, e_mv, i_mv = f.step("move_object")
    counterfactual_differs = bool(
        cf["a"]["event"] == "continuity" and cf["b"]["event"] == "cut"
        and not np.array_equal(a_obs, b_obs)
        and not np.array_equal(a_obs[-1], b_obs[-1])
        and e_fr == "frozen" and np.array_equal(o_fr[-1], before_cf)
        and e_fr_next == "still_frozen" and np.array_equal(o_fr_next[-1], before_cf)
        and i_fr_next["frame_idx"] == i_fr["frame_idx"]
        and e_mv == "object_moved"
        and abs(i_mv["feedback"]["motion_px"] - float(MOVE_X)) < 1e-6
        and not np.array_equal(o_mv[-1], before_cf)
        and not np.array_equal(o_mv[-1], a_obs[-1])
    )

    # 6. snapshot / restore exactness: scalar state + raw frame window bit-exact,
    #    and replaying the same action path reproduces identical observations.
    f.restore(snap_cut)
    before_obs = f.obs()
    before_hist = [h.copy() for h in f.hist]
    f.step("cut"); f.step("next_frame"); f.step("occlude"); f.step("freeze")
    f.restore(snap_cut)
    after_obs = f.obs()
    after_hist = [h.copy() for h in f.hist]
    fields = ("seed", "shot", "idx", "x", "y", "frozen", "occluded", "t",
              "last_event", "last_feedback")
    state_eq = all(f.__dict__[k] == snap_cut[k] for k in fields)
    hist_eq = (len(after_hist) == len(snap_cut["hist"])
               and all(np.array_equal(a, b) for a, b in zip(after_hist, snap_cut["hist"])))
    replay1 = [f.step("next_frame")[0].copy() for _ in range(2)]
    f.restore(snap_cut)
    replay2 = [f.step("next_frame")[0].copy() for _ in range(2)]
    replay_eq = all(np.array_equal(a, b) for a, b in zip(replay1, replay2))
    snapshot_restore_exact = bool(
        state_eq and hist_eq
        and np.array_equal(before_obs, after_obs)
        and all(np.array_equal(a, b) for a, b in zip(before_hist, after_hist))
        and replay_eq
    )

    checks = {
        "raw_frame_sequence": raw_frame_sequence,
        "temporal_continuity": temporal_continuity,
        "cut_event": cut_event,
        "occlusion": occlusion,
        "counterfactual_differs": counterfactual_differs,
        "snapshot_restore_exact": snapshot_restore_exact,
    }
    res = {
        "note": ("video interaction field v1: raw generated RGB frame sequences "
                 "(uint8 32x32, no tokenization/captions), actions next_frame/cut/"
                 "splice/move_object/freeze/occlude, world feedback measured from "
                 "raw frame transitions (continuity/motion/cut), snapshot/restore, "
                 "counterfactual replay; FIELD ONLY, not trained/相元"),
        "frame_height": H,
        "frame_width": W,
        "channels": 3,
        "frame_dtype": "uint8",
        "observation_shape": [WIN, H, W, 3],
        "cut_delta_threshold": CUT_DELTA,
        "actions": list(VideoInteractionField.actions),
        "checks": checks,
        "evidence": {
            "raw_frame_unique_colors": int(len(np.unique(base[-1].reshape(-1, 3), axis=0))),
            "raw_frame_min_max": [int(base.min()), int(base.max())],
            "continuity_events": events_c,
            "continuity_frame_deltas": [round(d, 6) for d in deltas_c],
            "continuity_motion_px": motions_c,
            "continuity_centroids": cents_c,
            "observation_window_deltas": raw_deltas,
            "cut": {
                "event": e_cut, "shot": i_cut["shot"], "frame_idx": i_cut["frame_idx"],
                "frame_delta": round(d_cut, 6), "threshold": CUT_DELTA,
                "next_event": e_after, "next_motion_px": i_after["feedback"]["motion_px"],
            },
            "splice": {
                "event": e_spl, "shot": i_spl["shot"], "frame_idx": i_spl["frame_idx"],
                "frame_delta": round(d_spl, 6),
            },
            "playback_to_edit_boundary": {
                "events": play_events,
                "frame_deltas": [round(d, 6) for d in play_deltas],
            },
            "occlusion": {
                "event": e_occ, "occluder_pixels": occ_pixels,
                "centroid_hidden": i_occ["feedback"]["centroid_cur"],
                "hidden_next_event": e_hid, "hidden_next_idx": i_hid["frame_idx"],
                "revealed_event": e_rev,
                "centroid_after_reveal": i_rev["feedback"]["centroid_cur"],
            },
            "counterfactual": {
                "next_frame_event": cf["a"]["event"], "cut_event": cf["b"]["event"],
                "last_frames_equal": bool(np.array_equal(a_obs[-1], b_obs[-1])),
                "freeze_event": e_fr, "frozen_next_event": e_fr_next,
                "move_event": e_mv, "move_motion_px": i_mv["feedback"]["motion_px"],
            },
            "snapshot_restore": {
                "state_equal": bool(state_eq), "hist_equal": bool(hist_eq),
                "obs_equal": bool(np.array_equal(before_obs, after_obs)),
                "replay_equal": bool(replay_eq),
            },
        },
        "all_checks": bool(all(checks.values())),
    }
    out_path = os.path.join(HERE, "video_interaction_field_v1_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    check()
