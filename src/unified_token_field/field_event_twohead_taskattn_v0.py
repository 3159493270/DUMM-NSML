# -*- coding: utf-8 -*-
"""Shared FieldModel with only TWO tasks (base 5 + fall 2), each with its own
attention layer; no 11-way pair competition. Balanced curriculum 480 / OOD 240;
3 seeds. Tests whether the collapse is task-count driven vs field-sharing."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_ood_balanced_v0 import scene_bal
from field_event_hier_action_v0 import build

D = 64
SEEDS = [31, 32, 33]
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]


class TwoTaskAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attn_base = nn.Linear(D, 1)
        self.attn_fall = nn.Linear(D, 1)
        self.head_base = nn.Linear(D + 5, 5)
        self.head_fall = nn.Linear(D + 5, 2)

    def _pool(self, h, attn):
        w = torch.softmax(attn(h), dim=1)
        return (h * w).sum(dim=1)

    def forward(self, ids, mids, act):
        h = self.field.encode(ids, mids)
        zb = self._pool(h, self.attn_base)
        zf = self._pool(h, self.attn_fall)
        xb = torch.cat([zb, act], dim=1)
        xf = torch.cat([zf, act], dim=1)
        return self.head_base(xb), self.head_fall(xf)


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
    tr_ids, tr_mids, tr_act, tr_base, tr_fall, _ = build(tr_scenes, rules, cb)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(ood_scenes, rules, cb)
    out = {"note": "shared FieldModel + two task-specific attention heads (base 5 + fall 2); "
                   "balanced curriculum 480 / OOD 240; 3 seeds; no slow loop; not L1/paper", "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = TwoTaskAttn()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(30):
            model.train()
            for i in range(0, len(tr_ids), 16):
                b = slice(i, i + 16)
                lb, lf = model(tr_ids[b], tr_mids[b], tr_act[b])
                loss = F.cross_entropy(lb, tr_base[b]) + F.cross_entropy(lf, tr_fall[b])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lb, lf = model(te_ids, te_mids, te_act)
            pb = lb.argmax(-1); pf = lf.argmax(-1)
            base_acc = float((pb == te_base).float().mean())
            fall_acc = float((pf == te_fall).float().mean())
            combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
            event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
        out["seeds"][str(seed)] = {"base_acc": base_acc, "fall_acc": fall_acc,
                                   "event_acc": event_acc}
    out["mean_base"] = float(np.mean([v["base_acc"] for v in out["seeds"].values()]))
    out["mean_fall"] = float(np.mean([v["fall_acc"] for v in out["seeds"].values()]))
    out["mean_event"] = float(np.mean([v["event_acc"] for v in out["seeds"].values()]))
    out["model_params"] = sum(p.numel() for p in model.parameters())
    open(os.path.join(HERE, "field_event_twohead_taskattn_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
