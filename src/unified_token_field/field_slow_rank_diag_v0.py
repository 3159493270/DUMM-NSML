# -*- coding: utf-8 -*-
"""Diagnostic: compare intrinsic effective rank of 40 contrastive embeddings
with effective rank of the slow memory matrix (before/after long prune).
If input rank is low, slow rank is not the only bottleneck."""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_learn_train_v0 import make_field
from field_contrastive_v0 import Encoder
from field_contrastive_v1 import collect_obs
from rule_field_fastslow_loop_v0 import LoopMemory
from field_contrastive_fastslow_v1 import svd_rank

D = 64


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
    z_sv, z_rank = svd_rank(z)
    mem = LoopMemory(D)
    buf = []
    for v in z:
        mem.write(v); buf.append(v.clone())
    mem.replay(buf, eta_slow=0.05)
    slow_before_sv, slow_before_rank = svd_rank(mem.slow)
    pruned = mem.prune(0.005)
    slow_after_sv, slow_after_rank = svd_rank(mem.slow)
    res = {
        "note": "rank diagnostic only; pretrained contrastive v1 encoder; no training; "
                "no labels; candidate symbols not atoms; not L1/paper",
        "n_fields": 40, "field_tokens": len(fields[0].tokens),
        "z_effective_rank": z_rank, "z_top5_singular_values": z_sv,
        "slow_before_prune_effective_rank": slow_before_rank,
        "slow_before_prune_top5": slow_before_sv,
        "pruned_slow_entries": pruned,
        "slow_after_prune_effective_rank": slow_after_rank,
        "slow_after_prune_top5": slow_after_sv,
    }
    open(os.path.join(HERE, "field_slow_rank_diag_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
