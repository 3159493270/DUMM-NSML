# -*- coding: utf-8 -*-
"""Joint 10-class OOD with base 5-class one-vs-one voting (trained once) plus
dedicated fall binary heads across seeds 31/32/33. Balances base-only OOD
training and balanced curriculum fall training; no slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_ood_balanced_v0 import scene_bal
from field_event_hier_action_v0 import build
from field_base_pairwise_vote_v0 import PairActionModel
from field_event_hier_vote_v0 import train_pair

D = 64
SEEDS = [31, 32, 33]


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    # base-only train (60 each)
    rngb = np.random.default_rng(20271001)
    base_tr = []
    for b in ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]:
        for _ in range(60):
            o, a, actual = scene_bal(b, rngb)
            base_tr.append((o, a, actual))
    # test 10 classes x24
    rngt = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rngt)
            te_scenes.append((o, a, actual))
    tr_cur, _ = make_data(48, 20265001)
    bt_ids, bt_mids, bt_act, bt_base, _, _ = build(base_tr, rules, cb)
    cu_ids, cu_mids, cu_act, _, cu_fall, _ = build(tr_cur, rules, cb)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(te_scenes, rules, cb)
    votes = torch.zeros(len(te_ids), 5)
    for i in range(5):
        for j in range(i + 1, 5):
            idx = torch.nonzero((bt_base == i) | (bt_base == j)).squeeze(1)
            labels = (bt_base == j).long()
            torch.manual_seed(31)  # deterministic base-pair init
            m = train_pair(bt_ids, bt_mids, bt_act, labels, idx)
            with torch.no_grad():
                p = m(te_ids, te_mids, te_act).argmax(-1)
            votes[:, i] += (p == 0).long()
            votes[:, j] += (p == 1).long()
    base_pred = votes.argmax(1)
    out = {"note": "joint base-OO voting + independent fall heads seeds 31/32/33; "
                   "no slow loop; not L1/paper", "n_test": 240, "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        fmodel = PairActionModel()
        opt = torch.optim.Adam(fmodel.parameters(), lr=1e-3)
        for epoch in range(30):
            fmodel.train()
            for i in range(0, len(cu_ids), 16):
                b = slice(i, i + 16)
                loss = F.cross_entropy(fmodel(cu_ids[b], cu_mids[b], cu_act[b]), cu_fall[b])
                opt.zero_grad(); loss.backward(); opt.step()
        fmodel.eval()
        with torch.no_grad():
            fall_pred = fmodel(te_ids, te_mids, te_act).argmax(-1)
        combined = [["moved", "blocked", "blocked_heavy", "pushed", "no_block"][int(b)] +
                    ("+fall" if int(f) else "") for b, f in zip(base_pred.tolist(), fall_pred.tolist())]
        out["seeds"][str(seed)] = {
            "fall_acc": float((fall_pred == te_fall).float().mean()),
            "joint_event_acc": float(np.mean([a == b for a, b in zip(combined, te_ev)])),
        }
    out["base_accuracy_240"] = float((base_pred == te_base).float().mean())
    out["mean_joint"] = float(np.mean([v["joint_event_acc"] for v in out["seeds"].values()]))
    out["std_joint"] = float(np.std([v["joint_event_acc"] for v in out["seeds"].values()]))
    open(os.path.join(HERE, "field_joint_fall_seed_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
