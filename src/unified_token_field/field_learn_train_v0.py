# -*- coding: utf-8 -*-
"""First self-supervised field encoder smoke: train FieldModel by next-token
prediction over 176-token field sequences (k-means image patch tokens + 56
candidate-rule symbols). No labels; no reward; no atoms claimed. Check whether
mean field vectors before/after training distinguish different observations
(negative diagnostic from fastslow_loop_v1: random model cosine ~0.99999)."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from rule_field_bridge_v1 import encode_rule
from rule_field_bridge_v2 import collect_images

D = 64
N_TRAIN = 200
N_TEST = 40


def make_field(obs, rules, cb):
    fld = UnifiedTokenField()
    for c in cb.encode(image_patches(obs, patch=4)):
        fld.append("image", "vq_patch", int(c))
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld


def stack_fields(fields):
    ids = torch.cat([f.to_tensors()[0] for f in fields], dim=0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], dim=0)
    return ids, mids


def mean_cos(h):
    z = F.normalize(h, dim=-1)
    c = z @ z.T
    n = c.shape[0]
    return float((c.sum() - c.diag().sum()) / (n * (n - 1)))


def encode_mean(model, ids, mids):
    model.eval()
    with torch.no_grad():
        h = model.encode(ids, mids)  # [B, T, D]
    return h.mean(dim=1)


def modality_cos(model, ids, mids):
    model.eval()
    with torch.no_grad():
        h = model.encode(ids, mids)  # [B, T, D]
    out = {}
    for name, sl in (("all", slice(None)), ("image", slice(0, 120)),
                     ("xiangyuan", slice(120, None)), ("last", slice(-1, None))):
        v = h[:, sl].mean(dim=1)
        out[name] = mean_cos(v)
    return out


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    imgs = collect_images(N_TRAIN + N_TEST, seed=20260810)
    X = np.vstack([image_patches(im, patch=4) for im in imgs])
    cb = KMeansCodebook(k=16, seed=20260810).fit(X, iters=30)
    # collect_images advances random actions; reset-only frames are identical
    fields = [make_field(o, rules, cb) for o in imgs]
    train_f, test_f = fields[:N_TRAIN], fields[N_TRAIN:]
    train_ids, train_mids = stack_fields(train_f)
    test_ids, test_mids = stack_fields(test_f)

    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    cos_before = modality_cos(model, test_ids, test_mids)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(3):
        model.train()
        perm = torch.randperm(train_ids.shape[0])
        ep_loss = []
        for i in range(0, len(perm), 8):
            idx = perm[i:i + 8]
            ids = train_ids[idx]; mids = train_mids[idx]
            logits = model(ids[:, :-1], mids[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE),
                                   ids[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss.append(float(loss.item()))
        losses.append(float(np.mean(ep_loss)))
    with torch.no_grad():
        cos_after = modality_cos(model, test_ids, test_mids)
        # test next-token loss
        model.eval()
        logits = model(test_ids[:, :-1], test_mids[:, :-1])
        test_loss = float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE),
                                          test_ids[:, 1:].reshape(-1)).item())
    sd_path = os.path.join(HERE, "field_learn_train_v0_model.pt")
    torch.save(model.state_dict(), sd_path)
    res = {
        "note": "self-supervised next-token FieldModel smoke; no labels/reward; k-means image tokens; "
                "candidate symbols not atoms; no slow loop/writeback; not L1/paper",
        "field_tokens": len(fields[0].tokens),
        "n_train_fields": len(train_f), "n_test_fields": len(test_f),
        "kmeans": {"patch": 4, "k": 16, "mse": round(cb.mse(X), 5)},
        "train_loss_by_epoch": losses,
        "test_next_token_loss": test_loss,
        "mean_pairwise_cosine_before": cos_before["all"],
        "mean_pairwise_cosine_after": cos_after["all"],
        "slice_cosine_before": cos_before,
        "slice_cosine_after": cos_after,
        "model_params": model.param_count(),
        "state_dict_saved": True,
    }
    open(os.path.join(HERE, "field_learn_train_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
