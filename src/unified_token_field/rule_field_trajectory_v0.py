# -*- coding: utf-8 -*-
"""Trajectory field v0: one RealRuleField episode with raw observation tokens,
control/action tokens, world feedback tokens, and candidate-rule symbols all in
ONE UnifiedTokenField. Control tokens use the unused text modality codes 0..4
(action) and 20..25 (feedback); these are control symbols, not language.
No training; no labels; candidate symbols not atoms; not L1/paper."""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from rule_field_bridge_v1 import encode_rule
from field_contrastive_v1 import collect_obs

D = 64
ACTION_CODES = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
EVENT_CODES = {"moved": 20, "blocked": 21, "blocked_heavy": 22, "pushed": 23,
               "no_block": 24, "fall": 25}


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20261101)
    env = RealRuleFieldV0(seed=20261101)
    obs, _ = env.reset()
    fld = UnifiedTokenField()
    events = []
    for t in range(3):
        for c in cb.encode(image_patches(obs, patch=4)):
            fld.append("image", "vq_patch", int(c))
        a = int(rng.integers(5))
        fld.append("text", "action_control", ACTION_CODES[a])
        obs, _, _, info = env.step(a)
        ev = info["event"].split("+")[0]
        events.append(ev)
        code = EVENT_CODES.get(ev, 25)
        fld.append("text", "feedback_control", code)
    # append final observation
    for c in cb.encode(image_patches(obs, patch=4)):
        fld.append("image", "vq_patch", int(c))
    # append candidate-rule symbols once
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    field_state = fld.to_state()
    fp = os.path.join(HERE, "rule_field_trajectory_v0_state.json")
    fld.save(fp)
    fld2 = UnifiedTokenField.load(fp); fld2.assert_unified()
    ids, mids = fld2.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    model.eval()
    with torch.no_grad():
        out = model(ids, mids)
    sd = os.path.join(HERE, "rule_field_trajectory_v0_model.pt")
    torch.save(model.state_dict(), sd)
    model2 = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    model2.load_state_dict(torch.load(sd, map_location="cpu", weights_only=True))
    model2.eval()
    with torch.no_grad():
        out2 = model2(ids, mids)
    res = {
        "note": "trajectory field v0; control tokens are text-modality symbols, not text; "
                "candidate symbols not atoms; keymap uses 3 transitions; no training; not L1/paper",
        "events": events,
        "field_summary": fld2.summary(),
        "field_roundtrip": fld2.to_state() == field_state,
        "forward_shape": list(out.shape),
        "model_params": model.param_count(),
        "state_dict_roundtrip_exact": bool(torch.equal(out, out2)),
        "control_action_codes": ACTION_CODES, "control_feedback_codes": EVENT_CODES,
    }
    open(os.path.join(HERE, "rule_field_trajectory_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
