# -*- coding: utf-8 -*-
"""OOD check: event readout model trained on 8 curated 1-2 block scene families
is evaluated on random 3-5 block scenes (new layouts, random agent/action).
No training; world feedback only; no slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from field_contrastive_v1 import collect_obs
from field_trajectory_event_v1 import EVENT_CODES
from field_event_readout_v0 import EventFieldModel, make_pre_field, CLASSES

D = 64


def ood_scene(rng):
    env = RealRuleFieldV0(seed=1)
    cells = [(r, c) for r in range(5) for c in range(5)]
    rng.shuffle(cells)
    n = int(rng.integers(3, 6))
    blocks = [{"pos": cells[i], "weight": "light" if rng.random() < 0.5 else "heavy"}
              for i in range(1, n + 1)]
    env.set_state(agent=cells[0], facing=int(rng.integers(4)), blocks=blocks)
    obs = env.obs()
    a = int(rng.integers(5))
    obs2, _, _, info = env.step(a)
    return obs, a, info["event"]


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20263000)
    scenes = [ood_scene(rng) for _ in range(240)]
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    labels = torch.tensor([CLASSES.index(ev) if ev in CLASSES else -1 for _, _, ev in scenes],
                          dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    model = EventFieldModel()
    model.load_state_dict(torch.load(os.path.join(HERE, "field_event_writeback_v0_model.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        pred = model(ids, mids).argmax(-1)
        known = labels >= 0
        acc = float((pred[known] == labels[known]).float().mean()) if known.any() else None
    counts = {}
    for _, _, ev in scenes:
        counts[ev] = counts.get(ev, 0) + 1
    res = {
        "note": "OOD random 3-5 block scenes; pretrained event model; no training; "
                "world feedback only; no slow loop; not L1/paper",
        "n_scenes": 240, "field_tokens": len(fields[0].tokens),
        "ood_event_accuracy_known": acc,
        "known_event_count": int(known.sum()), "unknown_event_count": int((~known).sum()),
        "event_counts": counts,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_ood_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
