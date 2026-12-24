# -*- coding: utf-8 -*-
"""All five base vs base+fall pairwise binary contrasts with random layouts and
new-seed test. Each pair: 120+120 train, 30+30 test; attention readout; no
feedback token in input; no slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_readout_v0 import EventFieldModel, make_pre_field
from field_event_curriculum_v1 import scene_for
from field_event_ood_v1 import EVENTS

D = 64
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]


def make_pair(base, n, seed):
    rng = np.random.default_rng(seed)
    scenes = []
    for ev in (base, base + "+fall"):
        for _ in range(n):
            obs, a, actual = scene_for(ev, rng)
            scenes.append((obs, a, actual))
    return scenes


def main():
    torch.manual_seed(11)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    out = {"note": "all 5 base/+fall pairwise binary contrasts; random layouts/new seeds; "
                   "no feedback token in input; no slow loop; not L1/paper", "pairs": {}}
    for pi, base in enumerate(BASES):
        tr = make_pair(base, 120, 20267000 + 2 * pi)
        te = make_pair(base, 30, 20267001 + 2 * pi)
        def build(scenes):
            fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
                      for o, a, _ in scenes]
            labels = torch.tensor([0 if actual == base else 1 for _, _, actual in scenes],
                                  dtype=torch.long)
            ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
            mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
            return ids, mids, labels
        tr_ids, tr_mids, tr_lab = build(tr)
        te_ids, te_mids, te_lab = build(te)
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
        acc = float((pred == te_lab).float().mean())
        conf = [[int(((te_lab == i) & (pred == j)).sum()) for j in range(2)] for i in range(2)]
        out["pairs"][base] = {"pair": [base, base + "+fall"], "test_n": len(te),
                              "test_accuracy": acc, "confusion": conf}
    open(os.path.join(HERE, "field_event_pairs_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
