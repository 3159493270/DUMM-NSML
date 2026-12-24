# -*- coding: utf-8 -*-
"""Contrastive v1 with more diverse observations: random block/agent states via
set_state (2-4 blocks, random weights/positions/facing), raw 48x40x3 obs ->
k-means image tokens + 56 candidate symbols = 176 tokens. InfoNCE with
differentiable attention readout; no labels/reward; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, OFFSET, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from field_learn_train_v0 import make_field, stack_fields
from field_contrastive_v0 import Encoder, augment, eval_retrieval

D = 64
N_TRAIN = 200
N_TEST = 40
EPOCHS = 10


def sample_obs(rng):
    env = RealRuleFieldV0(seed=1)
    cells = [(r, c) for r in range(5) for c in range(5)]
    rng.shuffle(cells)
    n = int(rng.integers(2, 5))
    blocks = [{"pos": cells[i], "weight": "light" if rng.random() < 0.5 else "heavy"}
              for i in range(1, n + 1)]
    env.set_state(agent=cells[0], facing=int(rng.integers(4)), blocks=blocks)
    return env.obs()


def collect_obs(n, seed):
    rng = np.random.default_rng(seed)
    return [sample_obs(rng) for _ in range(n)]


def main():
    torch.manual_seed(1)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    obss = collect_obs(N_TRAIN + N_TEST, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in obss])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    fields = [make_field(o, rules, cb) for o in obss]
    ids, mids = stack_fields(fields)
    tr, te = slice(0, N_TRAIN), slice(N_TRAIN, N_TRAIN + N_TEST)
    enc = Encoder()
    before = eval_retrieval(enc, ids[te], mids[te])
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    losses = []
    for epoch in range(EPOCHS):
        enc.train()
        perm = torch.randperm(N_TRAIN)
        ep = []
        for i in range(0, N_TRAIN, 16):
            idx = perm[i:i + 16]
            a = augment(ids[idx]); b = augment(ids[idx])
            z1 = enc(a, mids[idx]); z2 = enc(b, mids[idx])
            logits = z1 @ z2.T / 0.2
            labels = torch.arange(z1.shape[0])
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    after = eval_retrieval(enc, ids[te], mids[te])
    sd_path = os.path.join(HERE, "field_contrastive_v1.pt")
    torch.save(enc.state_dict(), sd_path)
    res = {
        "note": "contrastive v1 with random block/agent observations via set_state; "
                "no labels/reward; k-means image tokens + candidate symbols; not L1/paper",
        "field_tokens": len(fields[0].tokens),
        "n_train": N_TRAIN, "n_test": N_TEST, "epochs": EPOCHS,
        "kmeans": {"patch": 4, "k": 16, "mse": round(cb.mse(X), 5)},
        "train_loss_by_epoch": losses,
        "retrieval_before": before, "retrieval_after": after,
        "model_params": sum(p.numel() for p in enc.parameters()),
        "state_dict_saved": True,
    }
    open(os.path.join(HERE, "field_contrastive_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
