# -*- coding: utf-8 -*-
"""Online state_dict smoke: causal mean/cov (m2) + fast/slow buffers in one
nn.Module; 40 observations; save/load state_dict exactly; frozen whitening on
held-out observations. No training; no labels; candidate symbols not atoms."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_learn_train_v0 import make_field
from field_contrastive_v0 import Encoder
from field_contrastive_v1 import collect_obs
from field_contrastive_fastslow_v1 import svd_rank
from field_slow_centered_v0 import stable_rank, mean_cos

D = 64
EPS = 1e-2


class OnlineState(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("m2", torch.zeros(d, d))
        self.register_buffer("n", torch.zeros(()))
        self.register_buffer("fast", torch.zeros(d, d))
        self.register_buffer("slow", torch.zeros(d, d))

    def whiten(self, x):
        if float(self.n) < 2:
            return F.normalize(x.reshape(-1), dim=-1)
        cov = self.m2 / max(float(self.n) - 1.0, 1.0)
        eye = torch.eye(x.numel())
        evals, evecs = torch.linalg.eigh(cov + EPS * eye)
        W = evecs @ torch.diag(1.0 / torch.sqrt(evals.clamp_min(EPS))) @ evecs.T
        return F.normalize((x - self.mean) @ W, dim=-1)

    def write(self, x, eta_fast=0.2, eta_slow=0.02):
        x = x.detach().float().reshape(-1)
        w = self.whiten(x)
        outer = torch.outer(w, w)
        with torch.no_grad():
            self.fast.mul_(1.0 - eta_fast).add_(outer, alpha=eta_fast)
            self.slow.mul_(1.0 - eta_slow).add_(outer, alpha=eta_slow)
            n = float(self.n)
            delta = x - self.mean
            self.n.add_(1.0)
            self.mean.add_(delta / (n + 1.0))
            self.m2.add_(torch.outer(delta, x - self.mean))
        return w

    def prune(self, threshold=0.005):
        with torch.no_grad():
            mask = self.slow.abs() < threshold
            n = int(mask.sum().item())
            self.slow[mask] = 0.0
        return n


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
    mem = OnlineState(D)
    for v in z:
        mem.write(v)
    train_w = mem.prune(0.005)
    sv, rank = svd_rank(mem.slow)
    stable = stable_rank(mem.slow)
    # held-out: frozen whiten (no update) on last 10 observations
    held = torch.stack([mem.whiten(v) for v in z[-10:]])
    held_cos = mean_cos(held)
    sd_path = os.path.join(HERE, "field_online_state_v0.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = OnlineState(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = all(bool(torch.equal(mem.state_dict()[k], mem2.state_dict()[k]))
                for k in mem.state_dict())
    res = {
        "note": "online causal whitening + fast/slow state in one state_dict; no training; "
                "no labels; held-out frozen whiten is not trained; not L1/paper",
        "n_observations": 40, "field_tokens": len(fields[0].tokens),
        "state_dict_keys": sorted(mem.state_dict().keys()),
        "n": float(mem.n),
        "fast_norm": float(mem.fast.norm()), "slow_norm": float(mem.slow.norm()),
        "slow_effective_rank": rank, "slow_stable_rank": stable,
        "slow_top5_singular_values": sv,
        "pruned_slow_entries": train_w,
        "slow_sparsity": float((mem.slow == 0).float().mean()),
        "heldout_frozen_whiten_mean_cos": held_cos,
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "field_online_state_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
