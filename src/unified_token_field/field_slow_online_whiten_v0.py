# -*- coding: utf-8 -*-
"""Causal online whitening vs batch whitening for slow memory.
Online whitening uses only past observations to update mean/covariance before
whitening the current vector; batch whitening uses all 40 (transductive).
No training; no labels; mechanism diagnostic only; not L1/paper."""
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
from field_slow_centered_v0 import run_variant

D = 64


def online_whiten(z, eps=1e-2):
    out = []
    n = 0
    mean = torch.zeros(z.shape[1])
    M2 = torch.zeros(z.shape[1], z.shape[1])
    eye = torch.eye(z.shape[1])
    for x in z:
        if n == 0:
            w = x.clone()
        else:
            cov = M2 / max(n - 1, 1)
            evals, evecs = torch.linalg.eigh(cov + eps * eye)
            W = evecs @ torch.diag(1.0 / torch.sqrt(evals.clamp_min(eps))) @ evecs.T
            w = F.normalize((x - mean) @ W, dim=-1)
        out.append(w)
        # causal update: add current x only after computing its whitened form
        n += 1
        delta = x - mean
        mean = mean + delta / n
        M2 = M2 + torch.outer(delta, x - mean)
    return torch.stack(out)


def batch_whiten(z, eps=1e-5):
    zc = z - z.mean(0, keepdim=True)
    cov = zc.T @ zc / (zc.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)
    W = evecs @ torch.diag(1.0 / torch.sqrt(evals.clamp_min(eps))) @ evecs.T
    return F.normalize(zc @ W, dim=-1)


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
    zc = F.normalize(z - z.mean(0, keepdim=True), dim=-1)
    out = {
        "note": "causal online whitening vs batch whitening; batch is transductive; "
                "no training; no labels; mechanism only; not L1/paper",
        "n_observations": 40, "eps": 1e-2,
        "raw": run_variant(z, "raw"),
        "centered": run_variant(zc, "centered"),
        "online_whitened": run_variant(online_whiten(z, 1e-2), "online_white"),
        "batch_whitened": run_variant(batch_whiten(z), "batch_white"),
    }
    open(os.path.join(HERE, "field_slow_online_whiten_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
