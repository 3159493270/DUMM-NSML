# -*- coding: utf-8 -*-
"""Dedicated fall binary head (single attention + action one-hot) trained on the
balanced curriculum 480; test on balanced OOD 240; seeds 31/32/33. Tests
whether fall-head instability comes from sharing/competition with base head."""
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

D = 64
SEEDS = [31, 32, 33]


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    tr_scenes, _ = make_data(48, 20265001)
    rng = np.random.default_rng(20269000)
    ood_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rng)
            ood_scenes.append((o, a, actual))
    tr_ids, tr_mids, tr_act, _, tr_fall, _ = build(tr_scenes, rules, cb)
    te_ids, te_mids, te_act, _, te_fall, _ = build(ood_scenes, rules, cb)
    out = {"note": "dedicated fall binary head; balanced curriculum 480 / OOD 240; "
                   "seeds 31/32/33; no slow loop; not L1/paper", "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = PairActionModel()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(30):
            model.train()
            for i in range(0, len(tr_ids), 16):
                b = slice(i, i + 16)
                loss = F.cross_entropy(model(tr_ids[b], tr_mids[b], tr_act[b]), tr_fall[b])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(te_ids, te_mids, te_act).argmax(-1)
            acc = float((pred == te_fall).float().mean())
            tp = int(((pred == 1) & (te_fall == 1)).sum())
            tn = int(((pred == 0) & (te_fall == 0)).sum())
            fp = int(((pred == 1) & (te_fall == 0)).sum())
            fn = int(((pred == 0) & (te_fall == 1)).sum())
        out["seeds"][str(seed)] = {"fall_acc": acc,
                                   "tp": tp, "tn": tn, "fp": fp, "fn": fn}
    out["mean_fall_acc"] = float(np.mean([v["fall_acc"] for v in out["seeds"].values()]))
    out["std_fall_acc"] = float(np.std([v["fall_acc"] for v in out["seeds"].values()]))
    open(os.path.join(HERE, "field_fall_head_stability_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
