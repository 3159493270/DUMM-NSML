# -*- coding: utf-8 -*-
"""Balanced event curriculum: construct 10 event classes (base and base+fall)
explicitly via scene patterns; 60 each = 600; train/test attention readout.
No feedback token in input; no slow loop; candidate symbols not atoms; not L1."""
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
from field_event_ood_v1 import EVENTS, EVENT_CODES, CLASSES

D = 64


def scene_for(ev):
    env = RealRuleFieldV0(seed=1)
    # airborne block at (0,4) for +fall scenarios
    air = [{"pos": (0, 4), "weight": "light"}] if ev.endswith("+fall") else []
    base = ev.replace("+fall", "")
    if base == "moved":
        agent, facing, blocks, a = (4, 0), 0, [], 0
    elif base == "blocked":
        agent, facing, blocks, a = (4, 1), 3, [
            {"pos": (4, 2), "weight": "light"}, {"pos": (4, 3), "weight": "heavy"}], 4
    elif base == "blocked_heavy":
        agent, facing, blocks, a = (4, 1), 3, [{"pos": (4, 2), "weight": "heavy"}], 4
    elif base == "pushed":
        agent, facing, blocks, a = (4, 1), 3, [{"pos": (4, 2), "weight": "light"}], 4
    elif base == "no_block":
        agent, facing, blocks, a = (4, 0), 3, [], 4
    else:
        raise ValueError(ev)
    # keep air away from interaction, except base moved (agent (4,0)->(3,0))
    env.set_state(agent=agent, facing=facing, blocks=blocks + air)
    obs = env.obs()
    obs2, _, _, info = env.step(a)
    return obs, a, info["event"]


def main():
    torch.manual_seed(8)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    scenes = []; expected = []; mismatch = []
    for ev in EVENTS:
        for _ in range(60):
            obs, a, actual = scene_for(ev)
            scenes.append((obs, a, actual)); expected.append(ev)
            if actual != ev:
                mismatch.append({"expected": ev, "actual": actual})
    counts = Counter(actual for _, _, actual in scenes)
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    labels = torch.tensor([CLASSES.index(actual) for _, _, actual in scenes], dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    perm = torch.randperm(len(fields))
    tr, te = perm[:480], perm[480:]
    model = EventFieldModel(ncls=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(30):
        model.train(); ep = []
        for i in range(0, 480, 16):
            idx = tr[i:i + 16]
            loss = F.cross_entropy(model(ids[idx], mids[idx]), labels[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        pred = model(ids[te], mids[te]).argmax(-1)
        overall = float((pred == labels[te]).float().mean())
        loss_te = float(F.cross_entropy(model(ids[te], mids[te]), labels[te]).item())
    recalls = {}
    for j, c in enumerate(CLASSES):
        m = labels[te] == j
        recalls[c] = float((pred[m] == j).float().mean()) if m.any() else None
    present = [v for v in recalls.values() if v is not None]
    macro = sum(present) / len(present) if present else None
    res = {
        "note": "balanced scene-pattern curriculum for 10 events; no feedback token in input; "
                "no slow loop; candidate symbols not atoms; not L1/paper",
        "n_scenes": len(scenes), "n_train": 480, "n_test": len(te),
        "field_tokens": len(fields[0].tokens),
        "expected_counts": dict(Counter(expected)), "actual_counts": dict(counts),
        "mismatch_count": len(mismatch), "mismatch_head": mismatch[:10],
        "train_loss_by_epoch": losses, "test_loss": loss_te,
        "test_overall_accuracy": overall, "test_macro_accuracy": macro,
        "test_per_class_recall": recalls,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_curriculum_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
