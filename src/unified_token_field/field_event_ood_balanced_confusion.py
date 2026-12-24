# -*- coding: utf-8 -*-
"""Residual error breakdown for the balanced 3-5 block OOD hierarchical model:
10x10 combined-event confusion, base vs fall group accuracies, per-class recall.
Same seeds/split as field_event_ood_balanced_v0; no slow loop; not L1/paper."""
import json, os, sys
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_readout_v0 import make_pre_field
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_pairs_v0 import BASES
from field_event_hier_v0 import HierModel
from field_event_ood_balanced_v0 import scene_bal

D = 64


def build(scenes, rules, cb):
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    evs = [ev for _, _, ev in scenes]
    base_lab = torch.tensor([BASES.index(ev.replace("+fall", "")) for ev in evs], dtype=torch.long)
    fall_lab = torch.tensor([1 if ev.endswith("+fall") else 0 for ev in evs], dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    return ids, mids, base_lab, fall_lab, evs


def main():
    torch.manual_seed(15)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    tr_scenes, _ = make_data(48, 20265001)
    rng = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            obs, a, actual = scene_bal(ev, rng)
            te_scenes.append((obs, a, actual))
    tr_ids, tr_mids, tr_base, tr_fall, _ = build(tr_scenes, rules, cb)
    te_ids, te_mids, te_base, te_fall, te_ev = build(te_scenes, rules, cb)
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
        combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
    class_index = {e: i for i, e in enumerate(EVENTS)}
    conf = np.zeros((len(EVENTS), len(EVENTS)), dtype=int)
    for y, p in zip(te_ev, combined):
        conf[class_index[y], class_index[p]] += 1
    recalls = {}
    for e in EVENTS:
        m = [i for i, v in enumerate(te_ev) if v == e]
        recalls[e] = float(np.mean([combined[i] == e for i in m])) if m else None
    base_pred = [i for i, v in enumerate(combined) if not v.endswith("+fall")]
    fall_pred = [i for i, v in enumerate(combined) if v.endswith("+fall")]
    res = {
        "note": "balanced OOD residual confusion; train seed/split same as balanced v0; "
                "no slow loop; not L1/paper",
        "classes": EVENTS, "confusion": conf.tolist(),
        "test_overall": float(np.mean([a == b for a, b in zip(combined, te_ev)])),
        "base_accuracy": float((pb == te_base).float().mean()),
        "fall_accuracy": float((pf == te_fall).float().mean()),
        "per_event_recall": recalls,
        "predicted_base_count": len(base_pred),
        "predicted_fall_count": len(fall_pred),
        "true_base_count": int((te_fall == 0).sum()),
        "true_fall_count": int((te_fall == 1).sum()),
    }
    open(os.path.join(HERE, "field_event_ood_balanced_confusion_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
