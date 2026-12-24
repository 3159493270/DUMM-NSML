# -*- coding: utf-8 -*-
"""Balanced 3-5 block OOD test for the hierarchical base/fall readout: each
event pattern gets random floor distractors; train on the balanced curriculum
(480), test on 10 classes x24 = 240 balanced OOD scenes. No slow loop; not L1."""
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
from field_event_readout_v0 import make_pre_field
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_pairs_v0 import BASES
from field_event_hier_v0 import HierModel

D = 64


def scene_bal(ev, rng):
    env = RealRuleFieldV0(seed=1)
    base = ev.replace("+fall", "")
    is_fall = ev.endswith("+fall")
    if base == "moved":
        c = int(rng.integers(0, 5)); agent, facing = (4, c), 0; blocks = []; a = 0
        excluded = {c}
    elif base == "blocked":
        c = int(rng.integers(0, 3)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "light"}, {"pos": (4, c + 2), "weight": "heavy"}]
        a = 4; excluded = {c, c + 1, c + 2}
    elif base == "blocked_heavy":
        c = int(rng.integers(0, 4)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "heavy"}]; a = 4; excluded = {c, c + 1}
    elif base == "pushed":
        c = int(rng.integers(0, 3)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "light"}]; a = 4; excluded = {c, c + 1, c + 2}
    elif base == "no_block":
        c = int(rng.integers(0, 5)); agent = (4, c); facing = 3 if c < 4 else 2
        front = c + 1 if c < 4 else c - 1
        blocks = []; a = 4; excluded = {c, front}
    else:
        raise ValueError(ev)
    air = [{"pos": (0, int(rng.integers(0, 5))), "weight": "light"}] if is_fall else []
    free = [col for col in range(5) if col not in excluded]
    rng.shuffle(free)
    n_extra = int(rng.integers(0, 3))  # 0..2 distractors
    extras = [{"pos": (4, col), "weight": "light" if rng.random() < 0.5 else "heavy"}
              for col in free[:min(n_extra, len(free))]]
    env.set_state(agent=agent, facing=facing, blocks=blocks + air + extras)
    obs = env.obs()
    obs2, _, _, info = env.step(a)
    return obs, a, info["event"]


def main():
    torch.manual_seed(14)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    tr_scenes, _ = make_data(48, 20265001)
    rng = np.random.default_rng(20269000)
    te_scenes = []; mism = []
    for ev in EVENTS:
        for _ in range(24):
            obs, a, actual = scene_bal(ev, rng)
            te_scenes.append((obs, a, actual))
            if actual != ev:
                mism.append({"expected": ev, "actual": actual})

    def build(scenes):
        fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
                  for o, a, _ in scenes]
        evs = [ev for _, _, ev in scenes]
        base_lab = torch.tensor([BASES.index(ev.replace("+fall", "")) for ev in evs], dtype=torch.long)
        fall_lab = torch.tensor([1 if ev.endswith("+fall") else 0 for ev in evs], dtype=torch.long)
        ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
        mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
        return ids, mids, base_lab, fall_lab, evs

    tr_ids, tr_mids, tr_base, tr_fall, _ = build(tr_scenes)
    te_ids, te_mids, te_base, te_fall, te_ev = build(te_scenes)
    model = HierModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, len(tr_ids), 16):
            lb, lf = model(tr_ids[i:i + 16], tr_mids[i:i + 16])
            loss = F.cross_entropy(lb, tr_base[i:i + 16]) + F.cross_entropy(lf, tr_fall[i:i + 16])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        lb, lf = model(te_ids, te_mids)
        pb = lb.argmax(-1); pf = lf.argmax(-1)
        base_acc = float((pb == te_base).float().mean())
        fall_acc = float((pf == te_fall).float().mean())
        combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
    res = {
        "note": "balanced 3-5 block OOD test with floor distractors; hierarchical model trained on "
                "balanced curriculum; no slow loop; not L1/paper",
        "n_train": 480, "n_test": len(te_scenes), "mismatch_count": len(mism),
        "mismatch_head": mism[:10],
        "test_base_accuracy": base_acc, "test_fall_accuracy": fall_acc,
        "test_combined_event_accuracy": event_acc,
        "test_event_counts": dict(Counter(te_ev)),
    }
    open(os.path.join(HERE, "field_event_ood_balanced_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
