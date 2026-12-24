# -*- coding: utf-8 -*-
"""Readout comparison for 40 field instances: raw cosine, frozen online-white
cosine, and fast/slow bilinear readout q^T M k (M=fast or slow). Query is an
augmented view of the same field. No training; no labels; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_learn_train_v0 import make_field
from field_contrastive_v0 import Encoder, augment
from field_contrastive_v1 import collect_obs
from field_online_state_v0 import OnlineState

D = 64


def top1_from_scores(scores):
    return float((scores.argmax(dim=1) == torch.arange(scores.shape[0])).float().mean())


def bilinear(q, M, k):
    # q,k normalized; score = q^T M k
    return (q @ M) @ k.T


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    obss = collect_obs(40, seed=20261020)
    fields = [make_field(o, rules, cb) for o in obss]
    enc = Encoder()
    enc.load_state_dict(torch.load(os.path.join(HERE, "field_contrastive_v1.pt"),
                                   map_location="cpu", weights_only=True))
    enc.eval()
    zs = []
    with torch.no_grad():
        for fld in fields:
            ids, mids = fld.to_tensors()
            zs.append(enc(ids, mids))
    keys = torch.cat(zs, dim=0)
    ids_all = torch.cat([fld.to_tensors()[0] for fld in fields], 0)
    mids_all = torch.cat([fld.to_tensors()[1] for fld in fields], 0)
    with torch.no_grad():
        queries = enc(augment(ids_all), mids_all)
    mem = OnlineState(D)
    for v in keys:
        mem.write(v)
    keys_w = torch.stack([mem.whiten(k) for k in keys])
    queries_w = torch.stack([mem.whiten(v) for v in queries])
    raw = top1_from_scores(F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).T)
    white = top1_from_scores(F.normalize(queries_w, dim=-1) @ F.normalize(keys_w, dim=-1).T)
    fast_t = top1_from_scores(bilinear(queries_w, mem.fast, keys_w))
    slow_t = top1_from_scores(bilinear(queries_w, mem.slow, keys_w))
    res = {
        "note": "readout comparison only; query=augmented view; no training; no labels; not L1/paper",
        "n": 40,
        "raw_cosine_top1": raw,
        "frozen_white_cosine_top1": white,
        "fast_bilinear_top1": fast_t,
        "slow_bilinear_top1": slow_t,
        "fast_norm": float(mem.fast.norm()), "slow_norm": float(mem.slow.norm()),
        "state_dict_keys": sorted(mem.state_dict().keys()),
    }
    open(os.path.join(HERE, "field_online_readout_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
