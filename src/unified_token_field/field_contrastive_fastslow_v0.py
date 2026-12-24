# -*- coding: utf-8 -*-
"""Contrastive encoder -> fast/slow loop smoke:
load the InfoNCE Encoder from field_contrastive_v0, encode 3 different real
observations (176-token fields), check pairwise cosine/top-1, then 3 online
fast/slow writes + replay + long prune + state_dict roundtrip.
No new training; no labels in this script; candidate symbols not atoms."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField
from native_vq_tokenizer import KMeansCodebook, image_patches
from rule_field_bridge_v2 import collect_images
from field_learn_train_v0 import make_field
from field_contrastive_v0 import Encoder
from rule_field_fastslow_loop_v0 import LoopMemory

D = 64


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    imgs = collect_images(3, seed=20260930)
    X = np.vstack([image_patches(im, patch=4) for im in imgs])
    cb = KMeansCodebook(k=16, seed=20260930).fit(X, iters=30)
    fields = [make_field(o, rules, cb) for o in imgs]
    enc = Encoder()
    enc.load_state_dict(torch.load(os.path.join(HERE, "field_contrastive_v0.pt"),
                                   map_location="cpu", weights_only=True))
    enc.eval()
    zs = []
    with torch.no_grad():
        for fld in fields:
            ids, mids = fld.to_tensors()
            zs.append(enc(ids, mids))
    z = torch.cat(zs, dim=0)  # [3, 64], normalized
    sim = z @ z.T
    top1 = float((sim.argmax(dim=1) == torch.arange(3)).float().mean())
    pairs = [float(F.cosine_similarity(z[i:i+1], z[j:j+1])) for i, j in ((0, 1), (0, 2), (1, 2))]

    mem = LoopMemory(D)
    buf = []
    for v in z:
        mem.write(v)
        buf.append(v.clone())
    fast_norm = float(mem.fast.norm())
    slow_before = float(mem.slow.norm())
    mem.replay(buf, eta_slow=0.05)
    slow_after = float(mem.slow.norm())
    delta_norm = float(mem.delta().norm())
    sv = torch.linalg.svdvals(mem.slow)
    p = sv / sv.sum()
    eff_rank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    pruned = mem.prune(0.005)
    sparsity = float((mem.slow == 0).float().mean())
    sd_path = os.path.join(HERE, "field_contrastive_fastslow_v0_state.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = LoopMemory(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = bool(torch.equal(mem.fast, mem2.fast) and torch.equal(mem.slow, mem2.slow))
    res = {
        "note": "contrastive encoder + fast/slow loop smoke; encoder pretrained InfoNCE; "
                "no new training/no labels here; candidate symbols not atoms; not L1/paper",
        "field_tokens": len(fields[0].tokens), "n_fields": 3,
        "pairwise_cosine": pairs, "retrieval_top1_3": top1,
        "fast_norm": fast_norm,
        "slow_norm_before_replay": slow_before,
        "slow_norm_after_replay": slow_after,
        "delta_norm": delta_norm,
        "slow_top5_singular_values": [float(v) for v in sv[:5]],
        "slow_effective_rank": eff_rank,
        "pruned_slow_entries": pruned,
        "slow_sparsity_after_prune": sparsity,
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "field_contrastive_fastslow_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
