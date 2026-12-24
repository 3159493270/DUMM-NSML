# -*- coding: utf-8 -*-
"""Class-weighted training for composite-event readout on random 3-5 block
scenes. Compare overall/macro/per-class test accuracy with the unweighted
v1 baseline (0.687). No feedback token in input; no slow loop; not L1/paper."""
import json, os, sys
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_readout_v0 import EventFieldModel, make_pre_field
from field_event_ood_v1 import scene, EVENTS, EVENT_CODES, CLASSES

D = 64


def main():
    torch.manual_seed(7)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20264000)
    scenes = [scene(rng) for _ in range(1200)]
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    labels = torch.tensor([CLASSES.index(ev) for _, _, ev in scenes], dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    perm = torch.randperm(1200)
    tr, te = perm[:900], perm[900:]
    train_counts = Counter(labels[tr].tolist())
    weights = torch.tensor([900.0 / (len(CLASSES) * max(train_counts.get(j, 1), 1))
                            for j in range(len(CLASSES))], dtype=torch.float32)
    model = EventFieldModel(ncls=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(30):
        model.train(); ep = []
        for i in range(0, 900, 16):
            idx = tr[i:i + 16]
            loss = F.cross_entropy(model(ids[idx], mids[idx]), labels[idx], weight=weights)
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
        "note": "class-weighted composite-event readout; baseline unweighted v1=0.687; "
                "no feedback token in input; no slow loop; not L1/paper",
        "event_space": EVENTS, "train_counts": {CLASSES[j]: train_counts.get(j, 0) for j in range(len(CLASSES))},
        "class_weights": {CLASSES[j]: float(weights[j]) for j in range(len(CLASSES))},
        "train_loss_by_epoch": losses,
        "test_loss": loss_te, "test_overall_accuracy": overall,
        "test_macro_accuracy": macro, "test_per_class_recall": recalls,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_balanced_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
