# -*- coding: utf-8 -*-
"""Compare raw / centered / PCA-whitened embeddings written to slow memory.
Whitening uses batch covariance (unsupervised, transductive; no labels).
Report input/slow effective+stable ranks, pruning, sparsity; no training; not L1."""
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
    zc = F.normalize(z - z.mean(dim=0, keepdim=True), dim=-1)
    # PCA whitening of centered batch (transductive; no labels)
    cov = (zc - zc.mean(0, keepdim=True)).T @ (zc - zc.mean(0, keepdim=True)) / (zc.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)
    inv = 1.0 / torch.sqrt(evals.clamp_min(1e-5))
    W = evecs @ torch.diag(inv) @ evecs.T
    zw = F.normalize(zc @ W, dim=-1)
    out = {"note": "raw/centered/whitened slow comparison; batch covariance is unsupervised "
                   "and transductive; no training; no labels; not L1/paper",
           "field_tokens": len(fields[0].tokens), "n_fields": 40,
           "raw": run_variant(z, "raw"),
           "centered": run_variant(zc, "centered"),
           "whitened": run_variant(zw, "whitened")}
    open(os.path.join(HERE, "field_slow_whiten_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
