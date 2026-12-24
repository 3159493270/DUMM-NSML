# -*- coding: utf-8 -*-
"""Scale test: how does slow-memory effective rank change with 3,5,10,20,40
different observations? Uses the pretrained contrastive v1 encoder and the
SAME 240-frame k-means codebook; no new training; no labels; mechanism only."""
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
N_LIST = [3, 5, 10, 20, 40]


def offdiag_cos(z):
    from torch.nn import functional as F
    c = F.cosine_similarity(z[:, None, :], z[None, :, :], dim=-1)
    n = z.shape[0]
    return float((c.sum() - c.diag().sum()) / (n * (n - 1)))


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
    z_all = torch.cat(zs, dim=0)
    out = {"note": "slow capacity v0; pretrained contrastive v1 encoder; same codebook; "
                   "no new training; no labels; not L1/paper", "n_fields": 40,
           "field_tokens": len(fields[0].tokens), "scales": {}}
    for n in N_LIST:
        z = z_all[:n]
        mem = LoopMemory(D)
        buf = []
        for v in z:
            mem.write(v); buf.append(v.clone())
        fast_norm = float(mem.fast.norm())
        slow_before = float(mem.slow.norm())
        mem.replay(buf, eta_slow=0.05)
        slow_after = float(mem.slow.norm())
        sv, rank = svd_rank(mem.slow)
        pruned = mem.prune(0.005)
        sparsity = float((mem.slow == 0).float().mean())
        out["scales"][str(n)] = {
            "mean_offdiag_cosine": offdiag_cos(z),
            "fast_norm": fast_norm,
            "slow_before": slow_before,
            "slow_after": slow_after,
            "delta_norm": float(mem.delta().norm()),
            "slow_top5_singular_values": sv,
            "slow_effective_rank": rank,
            "pruned": pruned,
            "sparsity_after_prune": sparsity,
        }
    # state roundtrip at n=40
    mem = LoopMemory(D)
    for v in z_all:
        mem.write(v)
    mem.replay([v.clone() for v in z_all], eta_slow=0.05)
    mem.prune(0.005)
    sd_path = os.path.join(HERE, "field_slow_capacity_v0_state.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = LoopMemory(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    out["state_dict_roundtrip_exact"] = bool(torch.equal(mem.fast, mem2.fast) and
                                             torch.equal(mem.slow, mem2.slow))
    open(os.path.join(HERE, "field_slow_capacity_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
