# -*- coding: utf-8 -*-
"""Diagnostic only: does the frozen image encoder give different embeddings for
different random field states? If pairwise MSE is ~0, the baseline .00009 is
because the encoder collapsed, not because the rules are trivial."""
import json, os, sys, torch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
from image_next_state_train_v7 import ImageEnc, D, randomize
from image_interaction_field_v1 import ImageInteractionField


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    enc = ImageEnc().to(dev)
    ck = torch.load(os.path.join(HERE, "runs", "image_next_state_v7.pt"), map_location="cpu")
    enc.load_state_dict(ck["enc"]); enc.eval()
    f = ImageInteractionField(seed=1); rng = np.random.default_rng(123)
    embs = []
    with torch.no_grad():
        for i in range(20):
            randomize(f, rng)
            embs.append(enc(f.obs()).cpu().numpy())
    E = np.stack(embs)
    pair = []
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            pair.append(float(np.mean((E[i] - E[j]) ** 2)))
    res = {"note": "image encoder diagnostic only; 20 random states",
           "embedding_var": round(float(np.var(E)), 6),
           "pairwise_mse_mean": round(float(np.mean(pair)), 6),
           "pairwise_mse_min": round(float(np.min(pair)), 6),
           "pairwise_mse_max": round(float(np.max(pair)), 6),
           "out_norm_mean": round(float(np.mean(np.sum(E ** 2, axis=(1, 2)))), 6)}
    open(os.path.join(HERE, "debug_image_encoder_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
