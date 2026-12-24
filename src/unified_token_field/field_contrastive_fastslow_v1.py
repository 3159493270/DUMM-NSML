# -*- coding: utf-8 -*-
"""Compare raw replay vs orthogonalized replay into slow memory, using the
pretrained contrastive encoder and 3 different observations. Orthogonal replay
subtracts earlier replay directions (Gram-Schmidt) before outer-product update
so slow is not dominated by one direction. No training; no labels; mechanism
only; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from rule_field_bridge_v2 import collect_images
from field_learn_train_v0 import make_field
from field_contrastive_v0 import Encoder
from rule_field_fastslow_loop_v0 import LoopMemory

D = 64


class OrthoMemory(LoopMemory):
    def replay_orthogonal(self, vectors, eta_slow=0.05):
        basis = []; residuals = []
        for v in vectors:
            w = v.reshape(-1).clone()
            for b in basis:
                w = w - torch.dot(w, b) * b
            if float(w.norm()) > 1e-6:
                basis.append(w / w.norm())
            residuals.append(w)
        with torch.no_grad():
            for w in residuals:
                outer = torch.outer(w, w)
                self.slow.mul_(1.0 - eta_slow).add_(outer, alpha=eta_slow)
        return [float(w.norm()) for w in residuals]


def svd_rank(m):
    sv = torch.linalg.svdvals(m)
    p = sv / sv.sum()
    eff = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    return [float(v) for v in sv[:5]], eff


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
    z = torch.cat(zs, dim=0)
    pairs = [float(F.cosine_similarity(z[i:i+1], z[j:j+1])) for i, j in ((0, 1), (0, 2), (1, 2))]

    raw = LoopMemory(D)
    for v in z:
        raw.write(v)
    raw.replay([v.clone() for v in z], eta_slow=0.05)
    raw_sv, raw_rank = svd_rank(raw.slow)

    orth = OrthoMemory(D)
    for v in z:
        orth.write(v)
    comp_norms = orth.replay_orthogonal([v.clone() for v in z], eta_slow=0.05)
    orth_sv, orth_rank = svd_rank(orth.slow)
    orth_pruned = orth.prune(0.005)
    orth_sparsity = float((orth.slow == 0).float().mean())
    sd_path = os.path.join(HERE, "field_contrastive_fastslow_v1_state.pt")
    torch.save(orth.state_dict(), sd_path)
    mem2 = OrthoMemory(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = bool(torch.equal(orth.fast, mem2.fast) and torch.equal(orth.slow, mem2.slow))
    res = {
        "note": "raw vs orthogonal replay into slow; pretrained contrastive encoder; no training; "
                "no labels; mechanism only; candidate symbols not atoms; not L1/paper",
        "field_tokens": len(fields[0].tokens), "n_fields": 3,
        "pairwise_cosine": pairs,
        "raw_slow_top5": raw_sv, "raw_slow_effective_rank": raw_rank,
        "orthogonal_component_norms": comp_norms,
        "orth_slow_top5": orth_sv, "orth_slow_effective_rank": orth_rank,
        "orth_pruned_slow_entries": orth_pruned,
        "orth_slow_sparsity": orth_sparsity,
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "field_contrastive_fastslow_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
