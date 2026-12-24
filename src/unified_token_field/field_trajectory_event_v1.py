# -*- coding: utf-8 -*-
"""One-step event prediction v1 with FULL event names (including '+fall') and
balanced curriculum scenes: 8 scene families x 30 = 240 fields, each 178
tokens (120 image + 1 action control + 1 feedback control + 56 rule symbols).
FieldModel predicts feedback token from the action position. No rewards/manual
labels; no slow loop; candidate symbols not atoms; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, OFFSET, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from rule_field_bridge_v1 import encode_rule
from field_contrastive_v1 import collect_obs

D = 64
EVENT_CODES = {"moved": 20, "blocked": 21, "blocked_heavy": 22, "pushed": 23,
               "no_block": 24, "moved+fall": 25, "pushed+fall": 26}
TARGETS = ["push_heavy", "push_light_blocked", "push_light_free", "no_block",
           "unsupported_fall", "stack_support_removed", "agent_support_fall", "stable_floor"]


def scene(target, rng):
    env = RealRuleFieldV0(seed=1)
    if target == "push_heavy":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        agent, facing = ((4, c - 1), 3) if side == 0 else ((4, c + 1), 2)
        env.set_state(agent=agent, facing=facing, blocks=[{"pos": (4, c), "weight": "heavy"}])
        a = 4
    elif target == "push_light_blocked":
        c = int(rng.integers(1, 4))
        env.set_state(agent=(4, c - 1), facing=3,
                      blocks=[{"pos": (4, c), "weight": "light"}, {"pos": (4, c + 1), "weight": "heavy"}])
        a = 4
    elif target == "push_light_free":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        agent, facing = ((4, c - 1), 3) if side == 0 else ((4, c + 1), 2)
        env.set_state(agent=agent, facing=facing, blocks=[{"pos": (4, c), "weight": "light"}])
        a = 4
    elif target == "no_block":
        c = int(rng.integers(0, 5))
        env.set_state(agent=(4, c), facing=3, blocks=[])
        a = 4
    elif target == "unsupported_fall":
        c = int(rng.integers(0, 5))
        env.set_state(agent=(4, (c + 1) % 5), facing=0, blocks=[{"pos": (1, c), "weight": "light"}])
        a = 0
    elif target == "stack_support_removed":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        agent, facing = ((4, c - 1), 3) if side == 0 else ((4, c + 1), 2)
        upper = "light" if rng.random() < 0.5 else "heavy"
        env.set_state(agent=agent, facing=facing,
                      blocks=[{"pos": (4, c), "weight": "light"}, {"pos": (3, c), "weight": upper}])
        a = 4
    elif target == "agent_support_fall":
        c = int(rng.integers(1, 4)); side = int(rng.integers(2))
        env.set_state(agent=(4, c), facing=2 if side == 0 else 3,
                      blocks=[{"pos": (3, c), "weight": "light"}])
        a = 2 if side == 0 else 3
    elif target == "stable_floor":
        c = int(rng.integers(0, 5)); agent_c = (c + 1) % 5
        env.set_state(agent=(4, agent_c), facing=0,
                      blocks=[{"pos": (4, c), "weight": "light" if rng.random() < 0.5 else "heavy"}])
        a = 0
    else:
        raise ValueError(target)
    obs = env.obs()
    obs2, _, _, info = env.step(a)
    return obs, a, info["event"]


def make_field(obs, action, event, rules, cb):
    fld = UnifiedTokenField()
    for c in cb.encode(image_patches(obs, patch=4)):
        fld.append("image", "vq_patch", int(c))
    fld.append("text", "action_control", action)
    fld.append("text", "feedback_control", EVENT_CODES[event])
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld


def main():
    torch.manual_seed(3)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20261300)
    fields = []; labels = []; events = []
    for target in TARGETS:
        for _ in range(30):
            obs, a, ev = scene(target, rng)
            f = make_field(obs, a, ev, rules, cb)
            fields.append(f); labels.append(OFFSET["text"] + EVENT_CODES[ev]); events.append(ev)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    lab = torch.tensor(labels, dtype=torch.long)
    perm = torch.randperm(240)
    tr, te = perm[:200], perm[200:]
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(8):
        model.train(); ep = []
        for i in range(0, 200, 8):
            idx = tr[i:i + 8]
            logits = model(ids[idx], mids[idx])
            sel = logits[:, 120, :]  # predict feedback at 121 from action at 120
            loss = F.cross_entropy(sel, lab[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        logits = model(ids[te], mids[te])
        sel = logits[:, 120, :]
        pred = sel.argmax(-1)
        acc = float((pred == lab[te]).float().mean())
        loss_te = float(F.cross_entropy(sel, lab[te]).item())
    counts = {k: int(sum(1 for e in events if e == k)) for k in EVENT_CODES}
    sd = os.path.join(HERE, "field_trajectory_event_v1.pt")
    torch.save(model.state_dict(), sd)
    res = {
        "note": "one-step full-event prediction; balanced 8 curriculum scenes x30; "
                "no reward/manual labels; no slow loop; candidate symbols not atoms; not L1/paper",
        "field_tokens": len(fields[0].tokens),
        "field_modalities": fields[0].summary()["by_modality"],
        "n_episodes": 240, "n_train": 200, "n_test": 40,
        "event_counts": counts,
        "train_loss_by_epoch": losses,
        "test_event_loss": loss_te, "test_event_accuracy": acc,
        "model_params": model.param_count(),
        "state_dict_saved": True,
    }
    open(os.path.join(HERE, "field_trajectory_event_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
