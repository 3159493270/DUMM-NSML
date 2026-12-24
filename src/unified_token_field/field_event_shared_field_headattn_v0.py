# -*- coding: utf-8 -*-
"""Shared FieldModel + action, but a separate attention layer per task (10 base
pair heads + 1 fall head). Tests whether collapse in shared_multihead came from
sharing the attention readout rather than the encoder. Base-only 300 +
curriculum 480 / balanced OOD 240; no slow loop; not L1."""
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
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
N_TASKS = len(PAIRS) + 1


class SharedFieldTaskAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attns = nn.ModuleList([nn.Linear(D, 1) for _ in range(N_TASKS)])
        self.heads = nn.ModuleList([nn.Linear(D + 5, 2) for _ in range(N_TASKS)])

    def encode(self, ids, mids, act):
        h = self.field.encode(ids, mids)  # [B,T,D]
        xs = []
        for k in range(N_TASKS):
            w = torch.softmax(self.attns[k](h), dim=1)
            z = (h * w).sum(dim=1)
            xs.append(torch.cat([z, act], dim=1))
        return h, xs

    def logits(self, ids, mids, act):
        _, xs = self.encode(ids, mids, act)
        return [self.heads[k](xs[k]) for k in range(N_TASKS)]


def main():
    torch.manual_seed(42)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rngb = np.random.default_rng(20271001)
    base_tr = []
    for b in BASES:
        for _ in range(60):
            o, a, actual = scene_bal(b, rngb)
            base_tr.append((o, a, actual))
    cur_tr, _ = make_data(48, 20265001)
    rngt = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rngt)
            te_scenes.append((o, a, actual))
    bt_ids, bt_mids, bt_act, bt_base, _, _ = build(base_tr, rules, cb)
    cu_ids, cu_mids, cu_act, _, cu_fall, _ = build(cur_tr, rules, cb)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(te_scenes, rules, cb)
    model = SharedFieldTaskAttn()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(20):
        model.train()
        pb_logits = model.logits(bt_ids, bt_mids, bt_act)
        pair_losses = []
        for k, (i, j) in enumerate(PAIRS):
            m = (bt_base == i) | (bt_base == j)
            y = (bt_base[m] == j).long()
            pair_losses.append(F.cross_entropy(pb_logits[k][m], y))
        fall_logits = model.logits(cu_ids, cu_mids, cu_act)[-1]
        loss = sum(pair_losses) / len(pair_losses) + F.cross_entropy(fall_logits, cu_fall)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        logits = model.logits(te_ids, te_mids, te_act)
        votes = torch.zeros(len(te_ids), 5)
        pair_acc = {}
        for k, (i, j) in enumerate(PAIRS):
            p = logits[k].argmax(-1)
            m = (te_base == i) | (te_base == j)
            pair_acc[f"{BASES[i]}_vs_{BASES[j]}"] = float(
                (p[m] == (te_base[m] == j).long()).float().mean())
            votes[:, i] += (p == 0).long()
            votes[:, j] += (p == 1).long()
        base_pred = votes.argmax(1)
        fall_pred = logits[-1].argmax(-1)
        combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(base_pred.tolist(), fall_pred.tolist())]
        base_acc = float((base_pred == te_base).float().mean())
        fall_acc = float((fall_pred == te_fall).float().mean())
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
    res = {
        "note": "shared FieldModel + per-task attention layers (10 pair + fall); base 300 + curriculum 480 / OOD 240; no slow loop; not L1/paper",
        "pair_acc": pair_acc, "base_acc": base_acc, "fall_acc": fall_acc,
        "joint_event_acc": event_acc,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_shared_field_headattn_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
