# -*- coding: utf-8 -*-
"""Balanced event curriculum v1 with LAYOUT RANDOMIZATION and held-out new-seed
test: 10 classes, each 48 train / 12 test; horizontal positions and airborne
column randomized; test scenes generated from a different seed. Attention
readout; no feedback token in input; no slow loop; not L1/paper."""
import json, os, sys
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from field_contrastive_v1 import collect_obs
from field_event_readout_v0 import EventFieldModel, make_pre_field
from field_event_ood_v1 import EVENTS, CLASSES

D = 64


def scene_for(ev, rng):
    env = RealRuleFieldV0(seed=1)
    base = ev.replace("+fall", "")
    air = [{"pos": (0, int(rng.integers(0, 5))), "weight": "light"}] if ev.endswith("+fall") else []
    if base == "moved":
        c = int(rng.integers(0, 5)); agent, facing, blocks, a = (4, c), 0, [], 0
    elif base == "blocked":
        c = int(rng.integers(0, 3)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "light"}, {"pos": (4, c + 2), "weight": "heavy"}]; a = 4
    elif base == "blocked_heavy":
        c = int(rng.integers(0, 4)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "heavy"}]; a = 4
    elif base == "pushed":
        c = int(rng.integers(0, 3)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "light"}]; a = 4
    elif base == "no_block":
        c = int(rng.integers(0, 5)); agent = (4, c)
        facing = 3 if c < 4 else 2; blocks = []; a = 4
    else:
        raise ValueError(ev)
    env.set_state(agent=agent, facing=facing, blocks=blocks + air)
    obs = env.obs()
    obs2, _, _, info = env.step(a)
    return obs, a, info["event"]


def make_data(n_per_class, seed):
    rng = np.random.default_rng(seed)
    scenes = []; expected = []; mismatch = []
    for ev in EVENTS:
        for _ in range(n_per_class):
            obs, a, actual = scene_for(ev, rng)
            scenes.append((obs, a, actual)); expected.append(ev)
            if actual != ev:
                mismatch.append({"expected": ev, "actual": actual})
    return scenes, mismatch


def main():
    torch.manual_seed(9)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    train_scenes, mismatch_tr = make_data(48, 20265001)
    test_scenes, mismatch_te = make_data(12, 20265002)
    def build(scenes):
        fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
                  for o, a, _ in scenes]
        labels = torch.tensor([CLASSES.index(actual) for _, _, actual in scenes], dtype=torch.long)
        ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
        mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
        return fields, ids, mids, labels
    tr_fields, tr_ids, tr_mids, tr_lab = build(train_scenes)
    te_fields, te_ids, te_mids, te_lab = build(test_scenes)
    model = EventFieldModel(ncls=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(30):
        model.train(); ep = []
        for i in range(0, len(tr_ids), 16):
            loss = F.cross_entropy(model(tr_ids[i:i + 16], tr_mids[i:i + 16]),
                                   tr_lab[i:i + 16])
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        pred = model(te_ids, te_mids).argmax(-1)
        overall = float((pred == te_lab).float().mean())
        loss_te = float(F.cross_entropy(model(te_ids, te_mids), te_lab).item())
    recalls = {}
    for j, c in enumerate(CLASSES):
        m = te_lab == j
        recalls[c] = float((pred[m] == j).float().mean()) if m.any() else None
    present = [v for v in recalls.values() if v is not None]
    macro = sum(present) / len(present) if present else None
    res = {
        "note": "balanced event curriculum v1; randomized horizontal positions/airborne columns; "
                "train seed 20265001 / test seed 20265002; no feedback token in input; no slow loop; not L1/paper",
        "n_train": len(train_scenes), "n_test": len(test_scenes),
        "field_tokens": len(tr_fields[0].tokens),
        "mismatch_train": len(mismatch_tr), "mismatch_test": len(mismatch_te),
        "train_loss_by_epoch": losses, "test_loss": loss_te,
        "test_overall_accuracy": overall, "test_macro_accuracy": macro,
        "test_per_class_recall": recalls,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_curriculum_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
