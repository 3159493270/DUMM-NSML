# -*- coding: utf-8 -*-
"""Held-out nearest-neighbor retrieval under the frozen online state:
first 30 observations build the causal state; last 10 are queries against
those 30 keys, raw vs frozen-white. No training; no labels; not L1/paper."""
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
from field_slow_centered_v0 import mean_cos

D = 64


def retrieval(q, k):
    qn = F.normalize(q, dim=-1)
    kn = F.normalize(k, dim=-1)
    sim = qn @ kn.T
    pred = sim.argmax(dim=1)
    return float((pred == torch.arange(len(q))).float().mean())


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
    z = torch.cat(zs, dim=0)
    # valid instance retrieval: query = augmented view of the same 40 fields
    ids_all = torch.cat([fld.to_tensors()[0] for fld in fields], 0)
    mids_all = torch.cat([fld.to_tensors()[1] for fld in fields], 0)
    with torch.no_grad():
        queries = enc(augment(ids_all), mids_all)
    keys = z
    mem = OnlineState(D)
    for v in keys:
        mem.write(v)
    keys_w = torch.stack([mem.whiten(k) for k in keys])
    queries_w = torch.stack([mem.whiten(v) for v in queries])
    res = {
        "note": "instance retrieval under frozen online white; query = augmented view of "
                "same field; no training; no labels; 40 keys/queries; not L1/paper",
        "n_keys": 40, "n_queries": 40,
        "raw_top1": retrieval(queries, keys),
        "frozen_white_top1": retrieval(queries_w, keys_w),
        "raw_query_keys_mean_cos": mean_cos(torch.cat([queries, keys], 0)),
        "frozen_white_query_keys_mean_cos": mean_cos(torch.cat([queries_w, keys_w], 0)),
        "state_dict_keys": sorted(mem.state_dict().keys()),
        "n": float(mem.n),
    }
    open(os.path.join(HERE, "field_online_retrieval_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
