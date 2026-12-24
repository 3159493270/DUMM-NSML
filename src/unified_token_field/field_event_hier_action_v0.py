# -*- coding: utf-8 -*-
"""Hierarchical base/fall heads with explicit action one-hot concatenated to
the attention-pooled field vector. Same balanced curriculum and balanced
3-5 block OOD test as before; test whether action information fixes base
confusion. No slow loop; not L1/paper."""
import json, os, sys
from collections import Counter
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
from field_event_readout_v0 import make_pre_field
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_pairs_v0 import BASES
from field_event_ood_balanced_v0 import scene_bal

D = 64


class HierActionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attn = nn.Linear(D, 1)
        self.head_base = nn.Linear(D + 5, len(BASES))
        self.head_fall = nn.Linear(D + 5, 2)

    def forward(self, ids, mids, act):
        h = self.field.encode(ids, mids)
        w = torch.softmax(self.attn(h), dim=1)
        z = (h * w).sum(dim=1)
        x = torch.cat([z, act], dim=1)
        return self.head_base(x), self.head_fall(x)


def build(scenes, rules, cb):
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    evs = [ev for _, _, ev in scenes]
    acts = F.one_hot(torch.tensor([a for _, a, _ in scenes], dtype=torch.long), 5).float()
    base_lab = torch.tensor([BASES.index(ev.replace("+fall", "")) for ev in evs], dtype=torch.long)
    fall_lab = torch.tensor([1 if ev.endswith("+fall") else 0 for ev in evs], dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    return ids, mids, acts, base_lab, fall_lab, evs


def main():
    torch.manual_seed(16)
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
    model = HierActionModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, len(tr_ids), 16):
            lb, lf = model(tr_ids[i:i + 16], tr_mids[i:i + 16], tr_act[i:i + 16])
            loss = F.cross_entropy(lb, tr_base[i:i + 16]) + F.cross_entropy(lf, tr_fall[i:i + 16])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        lb, lf = model(te_ids, te_mids, te_act)
        pb = lb.argmax(-1); pf = lf.argmax(-1)
        base_acc = float((pb == te_base).float().mean())
        fall_acc = float((pf == te_fall).float().mean())
        combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
        recalls = {}
        for e in EVENTS:
            m = [i for i, v in enumerate(te_ev) if v == e]
            recalls[e] = float(np.mean([combined[i] == e for i in m]))
    res = {
        "note": "hierarchical base/fall with explicit action one-hot; balanced curriculum 480 / "
                "balanced 3-5 block OOD 240; no slow loop; not L1/paper",
        "test_base_accuracy": base_acc, "test_fall_accuracy": fall_acc,
        "test_combined_event_accuracy": event_acc,
        "per_event_recall": recalls,
        "train_n": len(tr_scenes), "test_n": len(ood_scenes),
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_hier_action_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
