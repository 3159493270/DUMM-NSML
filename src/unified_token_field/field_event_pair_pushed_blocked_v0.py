# -*- coding: utf-8 -*-
"""Binary contrast pushed vs blocked on random 3-5 block OOD-style scenes
(with floor distractors). Tests whether the residual confusion is visual
insufficiency or multi-class competition. No slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_readout_v0 import EventFieldModel, make_pre_field
from field_event_ood_balanced_v0 import scene_bal

D = 64
PAIR = ["pushed", "blocked"]


def make_pair(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for ev in PAIR:
        for _ in range(n):
            o, a, actual = scene_bal(ev, rng)
            out.append((o, a, actual))
    return out


def build(scenes, rules, cb):
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    labels = torch.tensor([PAIR.index(actual) for _, _, actual in scenes], dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    return ids, mids, labels


def main():
    torch.manual_seed(17)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    tr = make_pair(120, 20270001)
    te = make_pair(30, 20270002)
    tr_ids, tr_mids, tr_lab = build(tr, rules, cb)
    te_ids, te_mids, te_lab = build(te, rules, cb)
    model = EventFieldModel(ncls=2)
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
    conf = [[int(((te_lab == i) & (pred == j)).sum()) for j in range(2)] for i in range(2)]
    res = {"note": "binary pushed vs blocked on 3-5 block OOD-style scenes; no slow loop; not L1/paper",
           "pair": PAIR, "train_n": len(tr), "test_n": len(te),
           "test_accuracy": float((pred == te_lab).float().mean()),
           "confusion": conf}
    open(os.path.join(HERE, "field_event_pair_pushed_blocked_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
