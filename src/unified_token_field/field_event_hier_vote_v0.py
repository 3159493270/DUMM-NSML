# -*- coding: utf-8 -*-
"""Joint 10-class OOD: base 5-class by one-vs-one pairwise voting + a binary
base/fall head. Pair models train on base-only OOD-style scenes; fall head
trains on the balanced 10-class curriculum; test on 240 balanced 3-5 block OOD
scenes. No slow loop; candidate symbols not atoms; not L1/paper."""
import json, os, sys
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
from field_event_ood_balanced_v0 import scene_bal
from field_base_pairwise_vote_v0 import PairActionModel

D = 64


def build(scenes, rules, cb):
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    acts = F.one_hot(torch.tensor([a for _, a, _ in scenes], dtype=torch.long), 5).float()
    evs = [ev for _, _, ev in scenes]
    base_lab = torch.tensor([BASES.index(ev.replace("+fall", "")) for ev in evs], dtype=torch.long)
    fall_lab = torch.tensor([1 if ev.endswith("+fall") else 0 for ev in evs], dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    return ids, mids, acts, base_lab, fall_lab, evs


def train_pair(ids, mids, acts, labels, idx):
    ids = ids[idx]; mids = mids[idx]; acts = acts[idx]; labels = labels[idx]
    model = PairActionModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        perm = torch.randperm(len(ids))
        for s in range(0, len(ids), 16):
            b = perm[s:s + 16]
            loss = F.cross_entropy(model(ids[b], mids[b], acts[b]), labels[b])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def main():
    torch.manual_seed(19)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    # base-only training (60 each)
    rngb = np.random.default_rng(20271001)
    base_tr_scenes = []
    for b in BASES:
        for _ in range(60):
            o, a, actual = scene_bal(b, rngb)
            base_tr_scenes.append((o, a, actual))
    # fall head training: balanced 10-class curriculum
    tr_cur, _ = make_data(48, 20265001)
    # test: balanced 3-5 block OOD 240
    rngt = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rngt)
            te_scenes.append((o, a, actual))
    bt_ids, bt_mids, bt_act, bt_base, _, _ = build(base_tr_scenes, rules, cb)
    cu_ids, cu_mids, cu_act, _, cu_fall, _ = build(tr_cur, rules, cb)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(te_scenes, rules, cb)
    # base OO pair models on base-only
    votes = torch.zeros(len(te_ids), 5)
    pair_acc = {}
    for i in range(5):
        for j in range(i + 1, 5):
            idx = torch.nonzero((bt_base == i) | (bt_base == j)).squeeze(1)
            pair_labels = (bt_base == j).long()
            m = train_pair(bt_ids, bt_mids, bt_act, pair_labels, idx)
            with torch.no_grad():
                p = m(te_ids, te_mids, te_act).argmax(-1)
            # evaluate only on test scenes whose true base is i or j
            true_base = te_base
            msk = (true_base == i) | (true_base == j)
            pair_acc[f"{BASES[i]}_vs_{BASES[j]}"] = float((p[msk] == (true_base[msk] == j).long()).float().mean())
            # vote: p=0 means i, p=1 means j
            votes[:, i] += (p == 0).long()
            votes[:, j] += (p == 1).long()
    base_pred = votes.argmax(1)
    # fall binary head on balanced curriculum
    idx_all = torch.arange(len(cu_ids))
    fmodel = train_pair(cu_ids, cu_mids, cu_act, cu_fall, idx_all)
    with torch.no_grad():
        fall_pred = fmodel(te_ids, te_mids, te_act).argmax(-1)
    combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(base_pred.tolist(), fall_pred.tolist())]
    base_acc = float((base_pred == te_base).float().mean())
    fall_acc = float((fall_pred == te_fall).float().mean())
    event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
    idx = {e: i for i, e in enumerate(EVENTS)}
    conf = np.zeros((10, 10), dtype=int)
    for y, p in zip(te_ev, combined):
        conf[idx[y], idx[p]] += 1
    res = {
        "note": "joint 10-class OOD: base OO pair voting + fall binary head; fall head trained on "
                "balanced curriculum, base pairs on base-only OOD; no slow loop; not L1/paper",
        "pair_accuracies": pair_acc,
        "base_accuracy": base_acc, "fall_accuracy": fall_acc,
        "combined_event_accuracy": event_acc,
        "confusion": conf.tolist(), "classes": EVENTS,
        "n_test": len(te_scenes),
    }
    open(os.path.join(HERE, "field_event_hier_vote_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
