# -*- coding: utf-8 -*-
"""Compare raw vs mean-centered embeddings written to slow memory.
Centering removes the shared direction before outer-product/replay updates;
report effective rank, stable rank, pruning and state roundtrip.
No new training; no labels; mechanism only; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_learn_train_v0 import make_field
from field_contrastive_v0 import Encoder
from field_contrastive_v1 import collect_obs
from rule_field_fastslow_loop_v0 import LoopMemory
from field_contrastive_fastslow_v1 import svd_rank

D = 64


def stable_rank(m):
    s = torch.linalg.svdvals(m)
    return float((s ** 2).sum() / (s[0] ** 2 + 1e-12))


def mean_cos(z):
    c = F.cosine_similarity(z[:, None, :], z[None, :, :], dim=-1)
    n = z.shape[0]
    return float((c.sum() - c.diag().sum()) / (n * (n - 1)))


def run_variant(z, tag):
    mem = LoopMemory(D)
    buf = []
    for v in z:
        mem.write(v); buf.append(v.clone())
    mem.replay(buf, eta_slow=0.05)
    before_sv, before_rank = svd_rank(mem.slow)
    before_stable = stable_rank(mem.slow)
    pruned = mem.prune(0.005)
    after_sv, after_rank = svd_rank(mem.slow)
    after_stable = stable_rank(mem.slow)
    return {
        "tag": tag, "mean_cos": mean_cos(z),
        "input_effective_rank": svd_rank(z)[1],
        "input_stable_rank": stable_rank(z),
        "slow_before_prune_effective_rank": before_rank,
        "slow_before_prune_stable_rank": before_stable,
        "slow_before_prune_top5": before_sv,
        "pruned": pruned,
        "slow_after_prune_effective_rank": after_rank,
        "slow_after_prune_stable_rank": after_stable,
        "slow_after_prune_top5": after_sv,
        "sparsity": float((mem.slow == 0).float().mean()),
    }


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
    raw = run_variant(z, "raw")
    zc = F.normalize(z - z.mean(dim=0, keepdim=True), dim=-1)
    centered = run_variant(zc, "centered")
    out = {"note": "mean-centering diagnostic; pretrained contrastive v1 encoder; "
                   "no training; no labels; mechanism only; not L1/paper",
           "field_tokens": len(fields[0].tokens), "n_fields": 40,
           "raw": raw, "centered": centered}
    open(os.path.join(HERE, "field_slow_centered_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
