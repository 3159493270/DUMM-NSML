# -*- coding: utf-8 -*-
"""Confusion diagnostic for the randomized balanced event curriculum v1:
does the model separate base vs +fall, or collapse to an air-block shortcut?
Train same split; 10x10 confusion; base/fall group accuracy. No slow loop."""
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
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS, EVENT_CODES, CLASSES

D = 64


def main():
    torch.manual_seed(9)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    train_scenes, _ = make_data(48, 20265001)
    test_scenes, _ = make_data(12, 20265002)

    def build(scenes):
        fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
                  for o, a, _ in scenes]
        labels = torch.tensor([CLASSES.index(actual) for _, _, actual in scenes], dtype=torch.long)
        ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
        mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
        return ids, mids, labels

    tr_ids, tr_mids, tr_lab = build(train_scenes)
    te_ids, te_mids, te_lab = build(test_scenes)
    model = EventFieldModel(ncls=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, len(tr_ids), 16):
            loss = F.cross_entropy(model(tr_ids[i:i + 16], tr_mids[i:i + 16]),
                                   tr_lab[i:i + 16])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(te_ids, te_mids).argmax(-1)
    conf = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for y, p in zip(te_lab.tolist(), pred.tolist()):
        conf[y, p] += 1
    base_idx = [i for i, c in enumerate(CLASSES) if not c.endswith("+fall")]
    fall_idx = [i for i, c in enumerate(CLASSES) if c.endswith("+fall")]

    def group_acc(idxs):
        m = torch.isin(te_lab, torch.tensor(idxs))
        return float((pred[m] == te_lab[m]).float().mean()) if m.any() else None

    res = {
        "note": "confusion diagnostic for v1 randomized curriculum; no slow loop; not L1/paper",
        "classes": CLASSES,
        "test_confusion": conf.tolist(),
        "base_accuracy": group_acc(base_idx),
        "fall_accuracy": group_acc(fall_idx),
        "base_as_fall_errors": int(sum(conf[i, j] for i in base_idx for j in fall_idx)),
        "fall_as_base_errors": int(sum(conf[i, j] for i in fall_idx for j in base_idx)),
        "test_overall": float((pred == te_lab).float().mean()),
    }
    open(os.path.join(HERE, "field_event_curriculum_v1_confusion_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
