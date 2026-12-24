# -*- coding: utf-8 -*-
"""Minimal cross-modal unified-field test: one flat field contains raw image
patch tokens (image modality) + one math digit token (math modality); target is
(digit + math) % 10. One shared FieldModel + attention readout; no per-modality
encoders, no captions. Controls: no-image / no-math / wrong-image. Toy only."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from field import MODALITY_IDS, VOCAB_SIZE

D = 64
SEEDS = [31, 32, 33]
PAD = 255


class CrossModalAdder(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attn = nn.Linear(D, 1)
        self.head = nn.Linear(D, 10)

    def forward(self, ids, mids):
        h = self.field.encode(ids, mids)
        w = torch.softmax(self.attn(h), dim=1)
        z = (h * w).sum(dim=1)
        return self.head(z)


def make_examples(images, labels, cb, rng):
    """Build flat unified fields from raw pixels + one math token."""
    out = []
    for img, d in zip(images, labels):
        codes = cb.encode(image_patches(img, 4)).tolist()
        m = int(rng.integers(0, 10))
        fld = UnifiedTokenField()
        for c in codes:
            fld.append("image", "vq_patch", int(c))
        fld.append("math", "digit", m)
        fld.assert_unified()
        out.append((fld, (int(d) + m) % 10, int(d), m))
    return out


def batch(fields, idx, n_img=4, mode="full", rng=None):
    ids = []; mids = []
    for i in idx:
        fld, _, _, _ = fields[i]
        toks = fld.tokens
        if mode == "no_image":
            for t in toks[:n_img]:
                ids.append(2 * 256 + PAD); mids.append(MODALITY_IDS["image"])
        elif mode == "no_math":
            for t in toks[:n_img]:
                ids.append(t.token_id); mids.append(t.modality_id)
            ids.append(1 * 256 + PAD); mids.append(MODALITY_IDS["math"])
            continue
        elif mode == "wrong_image" and rng is not None:
            j = int(rng.integers(0, len(fields)))
            for t in fields[j][0].tokens[:n_img]:
                ids.append(t.token_id); mids.append(t.modality_id)
        else:
            for t in toks[:n_img]:
                ids.append(t.token_id); mids.append(t.modality_id)
        if mode != "no_math":
            t = toks[-1]
            ids.append(t.token_id); mids.append(t.modality_id)
    n = len(idx)
    ids = torch.tensor(ids, dtype=torch.long).view(n, -1)
    mids = torch.tensor(mids, dtype=torch.long).view(n, -1)
    y = torch.tensor([fields[i][1] for i in idx], dtype=torch.long)
    return ids, mids, y


def main():
    data = load_digits()
    X = data.images.astype(np.float32)
    y = data.target.astype(int)
    rng = np.random.default_rng(20261224)
    order = rng.permutation(len(X))
    tr_idx = order[:1500]; te_idx = order[1500:]
    patches = np.vstack([image_patches(im, 4) for im in X[tr_idx]])
    cb = KMeansCodebook(k=32, seed=20261224).fit(patches, iters=30)
    tr = make_examples(X[tr_idx], y[tr_idx], cb, rng)
    te = make_examples(X[te_idx], y[te_idx], cb, rng)
    out = {"note": "one flat field: image patch tokens + math digit token -> (digit+math)%10; "
                  "shared FieldModel only; controls; toy, not L1/相元/paper evidence", "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = CrossModalAdder()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(250):
            model.train()
            perm = np.random.default_rng(seed + epoch).permutation(len(tr))
            for i in range(0, len(tr), 64):
                idx = perm[i:i + 64]
                ids, mids, yy = batch(tr, idx, mode="full")
                loss = F.cross_entropy(model(ids, mids), yy)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        res = {}
        with torch.no_grad():
            for mode in ("full", "no_image", "no_math", "wrong_image"):
                ids, mids, yy = batch(te, list(range(len(te))), mode=mode,
                                      rng=np.random.default_rng(seed + 99))
                p = model(ids, mids).argmax(-1)
                res[mode] = float((p == yy).float().mean())
        res["params"] = sum(p.numel() for p in model.parameters())
        out["seeds"][str(seed)] = res
    for k in ("full", "no_image", "no_math", "wrong_image"):
        out["mean_" + k] = float(np.mean([out["seeds"][str(s)][k] for s in SEEDS]))
    open(os.path.join(HERE, "crossmodal_field_add_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
