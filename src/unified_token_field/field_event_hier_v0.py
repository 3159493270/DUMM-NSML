# -*- coding: utf-8 -*-
"""Hierarchical readout: shared FieldModel + attention, TWO heads:
base event (5-way) and fall/no-fall (binary). Train jointly; combine at test.
Randomized balanced 10-event curriculum; new-seed test; no slow loop; not L1."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field_model import FieldModel
from field import MODALITY_IDS, VOCAB_SIZE
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_readout_v0 import make_pre_field
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_pairs_v0 import BASES

D = 64


class HierModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attn = nn.Linear(D, 1)
        self.head_base = nn.Linear(D, len(BASES))
        self.head_fall = nn.Linear(D, 2)

    def forward(self, ids, mids):
        h = self.field.encode(ids, mids)
        w = torch.softmax(self.attn(h), dim=1)
        z = (h * w).sum(dim=1)
        return self.head_base(z), self.head_fall(z)


def main():
    torch.manual_seed(12)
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
        evs = [actual for _, _, actual in scenes]
        base_lab = torch.tensor([BASES.index(ev.replace("+fall", "")) for ev in evs], dtype=torch.long)
        fall_lab = torch.tensor([1 if ev.endswith("+fall") else 0 for ev in evs], dtype=torch.long)
        ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
        mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
        return ids, mids, base_lab, fall_lab, evs

    tr_ids, tr_mids, tr_base, tr_fall, tr_ev = build(train_scenes)
    te_ids, te_mids, te_base, te_fall, te_ev = build(test_scenes)
    model = HierModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(30):
        model.train(); ep = []
        for i in range(0, len(tr_ids), 16):
            lb, lf = model(tr_ids[i:i + 16], tr_mids[i:i + 16])
            loss = F.cross_entropy(lb, tr_base[i:i + 16]) + F.cross_entropy(lf, tr_fall[i:i + 16])
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        lb, lf = model(te_ids, te_mids)
        pb = lb.argmax(-1); pf = lf.argmax(-1)
        base_acc = float((pb == te_base).float().mean())
        fall_acc = float((pf == te_fall).float().mean())
        combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
    res = {
        "note": "hierarchical base(5)+fall(2) heads sharing FieldModel/attention; randomized "
                "balanced curriculum; new-seed test; no feedback token; no slow loop; not L1/paper",
        "n_train": len(tr_ev), "n_test": len(te_ev),
        "field_tokens": len(train_scenes) and 177,
        "train_loss_by_epoch": losses,
        "test_base_accuracy": base_acc, "test_fall_accuracy": fall_acc,
        "test_combined_event_accuracy": event_acc,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_hier_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
