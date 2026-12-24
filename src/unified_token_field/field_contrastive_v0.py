# -*- coding: utf-8 -*-
"""Self-supervised contrastive field smoke: instance discrimination over 240
different RealRuleField observations, each a 176-token field (k-means image
tokens + 56 candidate symbols). Two views mask 20% of image tokens; shared
FieldModel + differentiable attention readout; InfoNCE loss. No labels/reward;
candidate symbols are not atoms; no slow loop; not L1/paper."""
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
from rule_field_bridge_v1 import encode_rule
from rule_field_bridge_v2 import collect_images
from field_learn_train_v0 import make_field, stack_fields

D = 64
N_TRAIN = 200
N_TEST = 40
EPOCHS = 10
IMAGE_OFFSET = OFFSET["image"]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attn = nn.Linear(D, 1)

    def forward(self, ids, mids):
        h = self.field.encode(ids, mids)  # [B, T, D]
        w = torch.softmax(self.attn(h), dim=1)
        z = (h * w).sum(dim=1)
        return F.normalize(z, dim=-1)


def augment(ids):
    # mask random image tokens with a random image code; rules unchanged
    v = ids.clone()
    B = v.shape[0]
    mask = torch.rand(B, 120) < 0.20
    rand = torch.randint(0, 16, (B, 120))
    v[:, :120] = torch.where(mask, IMAGE_OFFSET + rand, v[:, :120])
    return v


def eval_retrieval(enc, ids, mids):
    enc.eval()
    with torch.no_grad():
        z = enc(ids, mids)
    sim = z @ z.T
    n = z.shape[0]
    top1 = float((sim.argmax(dim=1) == torch.arange(n)).float().mean())
    off = (sim.sum() - sim.diag().sum()) / (n * (n - 1))
    return {"top1": top1, "mean_offdiag_cosine": float(off)}


def main():
    torch.manual_seed(0)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    imgs = collect_images(N_TRAIN + N_TEST, seed=20260810)
    X = np.vstack([image_patches(im, patch=4) for im in imgs])
    cb = KMeansCodebook(k=16, seed=20260810).fit(X, iters=30)
    fields = [make_field(o, rules, cb) for o in imgs]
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
            loss = 0.5 * (F.cross_entropy(logits, labels) +
                          F.cross_entropy(logits.T, labels))
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    after = eval_retrieval(enc, ids[te], mids[te])
    sd_path = os.path.join(HERE, "field_contrastive_v0.pt")
    torch.save(enc.state_dict(), sd_path)
    res = {
        "note": "self-supervised InfoNCE over field instances; no labels/reward; "
                "k-means image tokens + candidate symbols; attention readout; not L1/paper",
        "field_tokens": len(fields[0].tokens),
        "n_train": N_TRAIN, "n_test": N_TEST, "epochs": EPOCHS,
        "kmeans": {"patch": 4, "k": 16, "mse": round(cb.mse(X), 5)},
        "train_loss_by_epoch": losses,
        "retrieval_before": before, "retrieval_after": after,
        "test_slice_cosine_before_after": {
            "before": before["mean_offdiag_cosine"],
            "after": after["mean_offdiag_cosine"]},
        "model_params": sum(p.numel() for p in enc.parameters()),
        "state_dict_saved": True,
    }
    open(os.path.join(HERE, "field_contrastive_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
