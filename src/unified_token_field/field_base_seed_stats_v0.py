# -*- coding: utf-8 -*-
"""Multi-seed base 5-class OOD via one-vs-one voting: 10 pair models per seed,
trained on base-only OOD-style 300, tested on 240 balanced 3-5 OOD.
Seeds 31/32/33; no fall head; no slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_ood_v1 import EVENTS
from field_event_ood_balanced_v0 import scene_bal
from field_event_hier_action_v0 import build
from field_base_pairwise_vote_v0 import PairActionModel
from field_event_hier_vote_v0 import train_pair

D = 64
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]
SEEDS = [31, 32, 33]


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rngb = np.random.default_rng(20271001)
    tr = []
    for b in BASES:
        for _ in range(60):
            o, a, actual = scene_bal(b, rngb)
            tr.append((o, a, actual))
    rngt = np.random.default_rng(20269000)
    te = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rngt)
            te.append((o, a, actual))
    tr_ids, tr_mids, tr_act, tr_base, _, _ = build(tr, rules, cb)
    te_ids, te_mids, te_act, te_base, _, te_ev = build(te, rules, cb)
    out = {"note": "base 5-class OO voting multi-seed; no fall head; no slow loop; not L1/paper",
           "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        votes = torch.zeros(len(te_ids), 5)
        pair_acc = {}
        for i in range(5):
            for j in range(i + 1, 5):
                idx = torch.nonzero((tr_base == i) | (tr_base == j)).squeeze(1)
                labels = (tr_base == j).long()
                m = train_pair(tr_ids, tr_mids, tr_act, labels, idx)
                with torch.no_grad():
                    p = m(te_ids, te_mids, te_act).argmax(-1)
                # accuracy only on test true base i/j
                msk = (te_base == i) | (te_base == j)
                pair_acc[f"{BASES[i]}_vs_{BASES[j]}"] = float(
                    (p[msk] == (te_base[msk] == j).long()).float().mean())
                votes[:, i] += (p == 0).long()
                votes[:, j] += (p == 1).long()
        pred = votes.argmax(1)
        out["seeds"][str(seed)] = {
            "base_acc_240": float((pred == te_base).float().mean()),
            "pair_acc": pair_acc,
        }
    out["mean_base_acc"] = float(np.mean([v["base_acc_240"] for v in out["seeds"].values()]))
    out["std_base_acc"] = float(np.std([v["base_acc_240"] for v in out["seeds"].values()]))
    open(os.path.join(HERE, "field_base_seed_stats_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
