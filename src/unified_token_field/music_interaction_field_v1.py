# -*- coding: utf-8 -*-
"""Music interaction rule field v1 (相元可得性 conformance candidate).

Raw 8 kHz float32 sine-wave observations (no tokenization, no quantization).
The agent can act: octave_up / octave_down / detune / transpose_up / beat_on /
beat_off.  Feedback events are emitted by the world state, not a label table.
World state can be snapshotted / restored and counterfactually replayed.

This is a field + interaction cross-section, NOT a trained model / NOT 相元.
"""
import copy
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 8000          # raw 8 kHz waveform
N = 2000           # 0.25 s window
BASE_HZ = 220.0    # A3
BEAT_HZ = 8.0      # 8 pulses per second


class MusicInteractionField:
    """Actions: 0 octave_up, 1 octave_down, 2 detune, 3 transpose_up,
    4 beat_on, 5 beat_off.  Strings with the same names are also accepted."""

    actions = ("octave_up", "octave_down", "detune", "transpose_up",
               "beat_on", "beat_off")
    sample_rate = SR
    n_samples = N

    def __init__(self):
        # world state (plain scalars -> snapshot equality is exact)
        self.base_hz = BASE_HZ
        self.octave = 0            # octave shift, capped to [-2, 2]
        self.detune_cents = 0.0    # fine detune in cents, capped to [0, 100]
        self.semitone = 0          # transpose in semitones, capped to [0, 12]
        self.beat_on = False
        self.beat_hz = BEAT_HZ
        self.last_event = "reset"
        self.t = 0

    # ---- world state helpers -------------------------------------------------
    def freq_hz(self):
        return float(self.base_hz
                     * (2.0 ** self.octave)
                     * (2.0 ** (self.semitone / 12.0))
                     * (2.0 ** (self.detune_cents / 1200.0)))

    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    def restore(self, snap):
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snap))

    # ---- observable: raw waveform, no tokens ---------------------------------
    def obs(self):
        """Raw 8 kHz sine waveform, float32, shape (N,)."""
        t = np.arange(N, dtype=np.float64) / SR
        carrier = np.sin(2.0 * np.pi * self.freq_hz() * t)
        if self.beat_on:
            # rhythmic amplitude envelope (8 Hz pulses), still a raw waveform
            env = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * self.beat_hz * t))
            carrier = carrier * env
        return (0.5 * carrier).astype(np.float32)

    # ---- action / world feedback --------------------------------------------
    def _action_name(self, action):
        if isinstance(action, str):
            if action not in self.actions:
                raise ValueError("unknown action: %r" % (action,))
            return action
        if isinstance(action, (int, np.integer)) and 0 <= int(action) < len(self.actions):
            return self.actions[int(action)]
        raise ValueError("action must be 0..%d or a name in %r" % (len(self.actions) - 1, self.actions))

    def step(self, action):
        name = self._action_name(action)
        self.t += 1
        if name == "octave_up":
            if self.octave < 2:
                self.octave += 1
                event = "octave_up"
            else:
                event = "octave_blocked"
        elif name == "octave_down":
            if self.octave > -2:
                self.octave -= 1
                event = "octave_down"
            else:
                event = "octave_blocked"
        elif name == "detune":
            if self.detune_cents < 100.0:
                self.detune_cents += 20.0
                event = "detuned"
            else:
                event = "detune_blocked"
        elif name == "transpose_up":
            if self.semitone < 12:
                self.semitone += 1
                event = "transposed"
            else:
                event = "transpose_blocked"
        elif name == "beat_on":
            if not self.beat_on:
                self.beat_on = True
                event = "beat_on"
            else:
                event = "no_change"
        else:  # beat_off
            if self.beat_on:
                self.beat_on = False
                event = "beat_off"
            else:
                event = "no_change"
        self.last_event = event
        return self.obs(), event, self.info()

    def info(self):
        return {
            "base_hz": self.base_hz,
            "frequency_hz": self.freq_hz(),
            "octave": self.octave,
            "detune_cents": self.detune_cents,
            "semitone": self.semitone,
            "beat_on": self.beat_on,
            "beat_hz": self.beat_hz,
            "event": self.last_event,
            "t": self.t,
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


# ---- check-only observable analysis (never fed back into the field) ---------
def estimate_hz(wave, sr=SR):
    """Frequency estimate from positive-going zero crossings of the raw wave."""
    w = np.asarray(wave, dtype=np.float64)
    w = w - w.mean()
    idx = np.where((w[:-1] <= 0.0) & (w[1:] > 0.0))[0]
    if len(idx) < 2:
        return 0.0
    denom = w[idx + 1] - w[idx]
    frac = -w[idx] / denom
    times = (idx + frac) / sr
    periods = np.diff(times)
    return float(1.0 / np.mean(periods))


def frame_rms(wave, frame=200):
    w = np.asarray(wave, dtype=np.float64)
    n = (len(w) // frame) * frame
    frames = w[:n].reshape(-1, frame)
    return np.sqrt(np.mean(frames * frames, axis=1))


def check():
    f = MusicInteractionField()
    base_obs = f.obs()
    base_hz = estimate_hz(base_obs)
    snap = f.snapshot()

    # raw observable: continuous 8 kHz float32 waveform, not quantized tokens.
    # (220 Hz sampled at 8000 Hz has a 400-sample period -> 210 distinct
    # float32 sample values in this window, far above an 8-bit level count.)
    raw_waveform_8khz = bool(
        SR == 8000
        and base_obs.dtype == np.float32
        and np.issubdtype(base_obs.dtype, np.floating)
        and base_obs.shape == (N,)
        and np.isfinite(base_obs).all()
        and np.ptp(base_obs) > 0.5
        and len(np.unique(base_obs)) > 100
    )

    # octave up / down: world event + observable frequency ratio 2 / 0.5
    o_up, e_up, _ = f.step("octave_up")
    hz_up = estimate_hz(o_up)
    f.restore(snap)
    o_dn, e_dn, _ = f.step("octave_down")
    hz_dn = estimate_hz(o_dn)
    octave_event = bool(
        e_up == "octave_up" and e_dn == "octave_down"
        and abs(hz_up / base_hz - 2.0) < 0.01
        and abs(hz_dn / base_hz - 0.5) < 0.01
    )

    # detune (+20 cents): event + observable frequency ratio 2^(20/1200)
    f.restore(snap)
    o_det, e_det, _ = f.step("detune")
    hz_det = estimate_hz(o_det)
    detune_ratio_expected = 2.0 ** (20.0 / 1200.0)
    detune_event = bool(
        e_det == "detuned"
        and abs(hz_det / base_hz - detune_ratio_expected) < 0.003
        and not np.array_equal(o_det, base_obs)
    )

    # transpose (+1 semitone): event + observable frequency ratio 2^(1/12)
    f.restore(snap)
    o_tr, e_tr, _ = f.step("transpose_up")
    hz_tr = estimate_hz(o_tr)
    transpose_event = bool(
        e_tr == "transposed"
        and abs(hz_tr / base_hz - 2.0 ** (1.0 / 12.0)) < 0.005
    )

    # beat on / off: world events + observable envelope modulation
    f.restore(snap)
    o_on, e_on, _ = f.step("beat_on")
    o_off, e_off, _ = f.step("beat_off")
    env_std_off = float(frame_rms(base_obs).std())
    env_std_on = float(frame_rms(o_on).std())
    beat_event = bool(
        e_on == "beat_on" and e_off == "beat_off"
        and env_std_on > 0.03
        and env_std_on > 2.5 * env_std_off + 1e-6
        and np.array_equal(o_off, base_obs)
    )

    # counterfactual replay: same snapshot -> octave_up vs detune
    f.restore(snap)
    cf = f.counterfactual("octave_up", "detune")
    cf_obs_a = np.asarray(cf["a"]["obs"], dtype=np.float32)
    cf_obs_b = np.asarray(cf["b"]["obs"], dtype=np.float32)
    cf_hz_a = estimate_hz(cf_obs_a)
    cf_hz_b = estimate_hz(cf_obs_b)
    cf_restored_exact = (f.snapshot() == snap)
    counterfactual_differs = bool(
        cf["a"]["event"] != cf["b"]["event"]
        and cf["a"]["event"] == "octave_up"
        and cf["b"]["event"] == "detuned"
        and not np.array_equal(cf_obs_a, cf_obs_b)
        and abs(cf_hz_a / cf_hz_b - 2.0 / detune_ratio_expected) < 0.02
        and cf_restored_exact
    )

    # snapshot / restore exactness (state dict + raw waveform bit-exact)
    f.restore(snap)
    before = f.obs()
    f.step("octave_up")
    f.step("transpose_up")
    f.step("beat_on")
    f.restore(snap)
    restored = f.obs()
    snapshot_restore_exact = bool(
        f.snapshot() == snap
        and np.array_equal(restored, before)
        and np.array_equal(f.obs(), base_obs)
        and cf_restored_exact
    )

    checks = {
        "raw_waveform_8khz": raw_waveform_8khz,
        "octave_event": octave_event,
        "detune_event": detune_event,
        "transpose_event": transpose_event,
        "beat_event": beat_event,
        "counterfactual_differs": counterfactual_differs,
        "snapshot_restore_exact": snapshot_restore_exact,
    }
    res = {
        "note": ("music interaction field v1: raw 8 kHz sine waveform (float32, "
                 "no tokenization/quantization), actions, world feedback, "
                 "snapshot/restore, counterfactual replay; FIELD ONLY, not trained/相元"),
        "sample_rate_hz": SR,
        "n_samples": N,
        "waveform_dtype": "float32",
        "actions": list(MusicInteractionField.actions),
        "checks": checks,
        "evidence": {
            "hz_base": round(base_hz, 3),
            "hz_octave_up": round(hz_up, 3),
            "hz_octave_down": round(hz_dn, 3),
            "hz_detuned_20c": round(hz_det, 3),
            "hz_transposed_1st": round(hz_tr, 3),
            "beat_env_std_off": round(env_std_off, 6),
            "beat_env_std_on": round(env_std_on, 6),
            "counterfactual_hz_a": round(cf_hz_a, 3),
            "counterfactual_hz_b": round(cf_hz_b, 3),
            "events": {
                "octave_up": e_up, "octave_down": e_dn, "detune": e_det,
                "transpose_up": e_tr, "beat_on": e_on, "beat_off": e_off,
            },
        },
        "all_checks": bool(all(checks.values())),
    }
    out_path = os.path.join(HERE, "music_interaction_field_v1_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    check()
