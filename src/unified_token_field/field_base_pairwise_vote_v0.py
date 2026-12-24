# -*- coding: utf-8 -*-
"""Base 5-class OOD via one-vs-one pairwise voting: share nothing but the same
field layout; each pair is a 2-class attention model with action one-hot.
Base-only scenes with floor distractors; new-seed test; no slow loop; not L1."""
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
from field_event_readout_v0 import make_pre_field
from field_event_pairs_v0 import BASES
from field_event_ood_balanced_v0 import scene_bal

D = 64


class PairActionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attn = nn.Linear(D, 1)
        self.head = nn.Linear(D + 5, 2)

    def forward(self, ids, mids, act):
        h = self.field.encode(ids, mids)
        w = torch.softmax(self.attn(h), dim=1)
        z = (h * w).sum(dim=1)
        return self.head(torch.cat([z, act], dim=1))


def main():
    torch.manual_seed(18)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)

    def make(n, seed):
        rng = np.random.default_rng(seed)
        scenes = []
        for b in BASES:
            for _ in range(n):
                o, a, actual = scene_bal(b, rng)
                scenes.append((o, a, actual))
        return scenes

    def build(scenes):
        fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
                  for o, a, _ in scenes]
        acts = F.one_hot(torch.tensor([a for _, a, _ in scenes], dtype=torch.long), 5).float()
        labels = torch.tensor([BASES.index(ev) for _, _, ev in scenes], dtype=torch.long)
        ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
        mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
        return ids, mids, acts, labels

    tr = make(60, 20271001)
    te = make(12, 20271002)
    tr_ids, tr_mids, tr_act, tr_lab = build(tr)
    te_ids, te_mids, te_act, te_lab = build(te)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    models = {}
    pair_acc = {}
    votes = torch.zeros(len(te), 5)
    for (i, j) in pairs:
        idx_tr = torch.isin(tr_lab, torch.tensor([i, j]))
        idx_te = torch.isin(te_lab, torch.tensor([i, j]))
        y_tr = (tr_lab[idx_tr] == j).long()
        y_te = (te_lab[idx_te] == j).long()
        model = PairActionModel()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(30):
            model.train()
            ids = tr_ids[idx_tr]; mids = tr_mids[idx_tr]; act = tr_act[idx_tr]
            for s in range(0, len(ids), 16):
                loss = F.cross_entropy(model(ids[s:s + 16], mids[s:s + 16], act[s:s + 16]),
                                       y_tr[s:s + 16])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            p = model(te_ids[idx_te], te_mids[idx_te], te_act[idx_te]).argmax(-1)
        acc = float((p == y_te).float().mean())
        pair_acc[f"{BASES[i]}_vs_{BASES[j]}"] = acc
        models[(i, j)] = model
        te_idx = torch.nonzero(idx_te).squeeze(1)
        votes[te_idx, torch.where(p == 0, torch.tensor(i), torch.tensor(j))] += 1
    pred = votes.argmax(1)
    conf = [[int(((te_lab == i) & (pred == j)).sum()) for j in range(5)] for i in range(5)]
    res = {
        "note": "base 5-class OOD via 10 one-vs-one pairwise action-attention models; "
                "no slow loop; not L1/paper",
        "n_train": len(tr), "n_test": len(te),
        "pair_accuracies": pair_acc,
        "vote_accuracy": float((pred == te_lab).float().mean()),
        "confusion": conf, "classes": BASES,
    }
    open(os.path.join(HERE, "field_base_pairwise_vote_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
