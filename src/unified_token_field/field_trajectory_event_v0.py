# -*- coding: utf-8 -*-
"""Trajectory event-prediction v0: 3-step RealRuleField episodes encoded as ONE
field (3x120 image tokens + 3 action control + 3 feedback control + 56 rule
symbols = 422 tokens). Train FieldModel to predict the next feedback token
from prior field tokens (teacher forcing on world feedback; no reward/labels).
No slow loop; candidate symbols not atoms; not L1/paper."""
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
ACTION_CODES = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
EVENT_CODES = {"moved": 20, "blocked": 21, "blocked_heavy": 22, "pushed": 23,
               "no_block": 24, "fall": 25}
CODE_EVENTS = {v: k for k, v in EVENT_CODES.items()}


def build_episode(seed, rules, cb):
    rng = np.random.default_rng(seed)
    env = RealRuleFieldV0(seed=seed)
    obs, _ = env.reset()
    fld = UnifiedTokenField()
    fb_pos = []; labels = []; events = []
    for t in range(3):
        for c in cb.encode(image_patches(obs, patch=4)):
            fld.append("image", "vq_patch", int(c))
        a = int(rng.integers(5))
        fld.append("text", "action_control", ACTION_CODES[a])
        obs, _, _, info = env.step(a)
        ev = info["event"].split("+")[0]
        events.append(ev)
        code = EVENT_CODES.get(ev, 25)
        fb_pos.append(len(fld.tokens))
        labels.append(OFFSET["text"] + code)
        fld.append("text", "feedback_control", code)
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld, fb_pos, labels, events


def stack(fields):
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    return ids, mids


def main():
    torch.manual_seed(2)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    N = 240
    fields = []; positions = []; labels = []; events = []
    for i in range(N):
        f, p, l, e = build_episode(20261200 + i, rules, cb)
        fields.append(f); positions.append(p); labels.append(l); events.extend(e)
    ids, mids = stack(fields)
    pos = torch.tensor(positions, dtype=torch.long)  # [N,3]
    lab = torch.tensor(labels, dtype=torch.long)     # [N,3]
    tr, te = slice(0, 200), slice(200, N)
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(8):
        model.train()
        perm = torch.randperm(200)
        ep = []
        for i in range(0, 200, 8):
            idx = perm[i:i + 8]
            logits = model(ids[idx], mids[idx])  # [B,T,V]
            # feedback at p: predict it from token p-1
            p = pos[idx] - 1
            b = torch.arange(len(idx))[:, None]
            sel = logits[b, p, :]  # [B,3,V]
            loss = F.cross_entropy(sel.reshape(-1, VOCAB_SIZE), lab[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        logits = model(ids[te], mids[te])
        p = pos[te] - 1
        b = torch.arange(40)[:, None]
        sel = logits[b, p, :]
        pred = sel.argmax(-1)
        target = lab[te]
        acc = float((pred == target).float().mean())
        per = [(pred[:, j] == target[:, j]).float().mean().item() for j in range(3)]
        test_loss = float(F.cross_entropy(sel.reshape(-1, VOCAB_SIZE),
                                          target.reshape(-1)).item())
    sd_path = os.path.join(HERE, "field_trajectory_event_v0.pt")
    torch.save(model.state_dict(), sd_path)
    event_counts = {k: int(sum(1 for e in events if e == k)) for k in EVENT_CODES}
    res = {
        "note": "FieldModel next-feedback prediction over 3-step trajectories; world feedback tokens only; "
                "no reward/manual labels; no slow loop; candidate symbols not atoms; not L1/paper",
        "field_tokens": len(fields[0].tokens),
        "field_modalities": fields[0].summary()["by_modality"],
        "n_episodes": N, "n_train": 200, "n_test": 40, "steps_per_episode": 3,
        "event_counts": event_counts,
        "train_loss_by_epoch": losses,
        "test_event_loss": test_loss, "test_event_accuracy": acc,
        "test_accuracy_by_step": per,
        "model_params": model.param_count(),
        "state_dict_saved": True,
    }
    open(os.path.join(HERE, "field_trajectory_event_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
