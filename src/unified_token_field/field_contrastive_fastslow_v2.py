# -*- coding: utf-8 -*-
"""Contrastive v1 encoder (diverse random-state observations) + fast/slow loop.
3 different observations, 176-token fields, 3 online writes + replay + prune.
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

D = 64


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    # refit the SAME k-means codebook used to train field_contrastive_v1
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    obss = collect_obs(3, seed=20261020)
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
    sim = z @ z.T
    pairs = [float(F.cosine_similarity(z[i:i+1], z[j:j+1]))
             for i, j in ((0, 1), (0, 2), (1, 2))]
    top1 = float((sim.argmax(dim=1) == torch.arange(3)).float().mean())
    mem = LoopMemory(D)
    buf = []
    for v in z:
        mem.write(v); buf.append(v.clone())
    fast_norm = float(mem.fast.norm())
    slow_before = float(mem.slow.norm())
    mem.replay(buf, eta_slow=0.05)
    slow_after = float(mem.slow.norm())
    delta_norm = float(mem.delta().norm())
    sv = torch.linalg.svdvals(mem.slow)
    p = sv / sv.sum()
    eff = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    pruned = mem.prune(0.005)
    sparsity = float((mem.slow == 0).float().mean())
    sd_path = os.path.join(HERE, "field_contrastive_fastslow_v2_state.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = LoopMemory(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = bool(torch.equal(mem.fast, mem2.fast) and torch.equal(mem.slow, mem2.slow))
    res = {
        "note": "contrastive v1 diverse obs + fast/slow loop; encoder pretrained; no new training; "
                "no labels; candidate symbols not atoms; not L1/paper",
        "field_tokens": len(fields[0].tokens), "n_fields": 3,
        "pairwise_cosine": pairs, "retrieval_top1_3": top1,
        "fast_norm": fast_norm, "slow_norm_before_replay": slow_before,
        "slow_norm_after_replay": slow_after, "delta_norm": delta_norm,
        "slow_top5_singular_values": [float(v) for v in sv[:5]],
        "slow_effective_rank": eff,
        "pruned_slow_entries": pruned, "slow_sparsity_after_prune": sparsity,
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "field_contrastive_fastslow_v2_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
