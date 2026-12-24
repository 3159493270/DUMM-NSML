# -*- coding: utf-8 -*-
"""Fix image representation: self-supervised autoencoder on raw image field states.
No token/language labels; reconstruct raw 32x32 RGB from the 4 continuous patch
tokens. Then check whether different states get separable embeddings."""
import json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
from image_next_state_train_v7 import ImageEnc, D, randomize
from image_interaction_field_v1 import ImageInteractionField


def main(steps=200):
    torch.set_num_threads(6); dev = dml.device()
    enc = ImageEnc().to(dev)
    dec = nn.Linear(4 * D, 3 * 32 * 32).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-4)
    f = ImageInteractionField(seed=1); rng = np.random.default_rng(20261224)
    hist = []; t0 = time.time()
    for step in range(steps):
        randomize(f, rng); img = torch.tensor(f.obs(), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0
        fe = enc(f.obs())                          # [4,D]
        rec = dec(fe.reshape(1, -1)).view(1, 3, 32, 32)
        loss = F.mse_loss(rec, img)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0); opt.step()
        hist.append(round(float(loss.item()), 5))
        if step < 2 or step % 50 == 0:
            print(json.dumps({"step": step, "rec_mse": hist[-1]}), flush=True)
    # embedding separability on 20 random heldout states
    embs = []
    with torch.no_grad():
        for i in range(20):
            randomize(f, rng); embs.append(enc(f.obs()).cpu().numpy())
    E = np.stack(embs); pair = []
    for i in range(20):
        for j in range(i + 1, 20):
            pair.append(float(np.mean((E[i] - E[j]) ** 2)))
    torch.save({"enc": enc.state_dict(), "dec": dec.state_dict()}, os.path.join(HERE, "runs", "image_encoder_ae_v0.pt"))
    res = {"note": "image raw-pixel autoencoder representation fix; no labels/tokens; not 相元",
           "steps": steps, "final_rec_mse": hist[-1],
           "embedding_pairwise_mse_mean": round(float(np.mean(pair)), 6),
           "embedding_pairwise_mse_min": round(float(np.min(pair)), 6),
           "embedding_pairwise_mse_max": round(float(np.max(pair)), 6),
           "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "image_encoder_ae_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
