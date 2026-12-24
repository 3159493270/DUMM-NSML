# -*- coding: utf-8 -*-
"""8-state representation diagnostic for the 16-patch 20M world model.
Compares raw pixels, patch encoder tokens, and 20M mean-pool field states."""
import json, os, sys, torch
import torch.nn.functional as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
from t3u_qvec_v5 import load_qvec
from image_interaction_field_v1 import ImageInteractionField
from image_patch_multistate_v0 import PatchEnc, randomize, D


def pair_stats(t):
    n = t.shape[0]; ds = []
    for i in range(n):
        for j in range(i + 1, n):
            ds.append(float(F.mse_loss(t[i], t[j]).item()))
    return {"min": round(min(ds), 6), "max": round(max(ds), 6), "mean": round(float(np.mean(ds)), 6)}


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    ck = torch.load(os.path.join(HERE, "runs", "image_patch_fixedenc_multistate_v0.pt"), map_location="cpu")
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    enc = PatchEnc().to(dev); enc.load_state_dict(ck["enc"]); enc.eval(); model.eval()
    f = ImageInteractionField(seed=1); raw = []; emb = []; hmean = []; eflat = []; hflat = []
    with torch.no_grad():
        for s in range(8):
            r = np.random.default_rng(100 + s); randomize(f, r); f.occluded = False
            o = f.obs()
            t = torch.tensor(o, dtype=torch.float32).permute(2, 0, 1).flatten() / 255.0
            fe = F.normalize(enc(o), dim=-1)
            ae = torch.zeros(1, D, device=dev); ae[0, 4] = 10.0
            embs = fe + ae; L = embs.shape[0]
            ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
            h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
            raw.append(t); emb.append(fe.mean(0)); hmean.append(h.mean(0))
            eflat.append(fe.reshape(-1)); hflat.append(h.reshape(-1))
    res = {"note": "8-state representation diagnostic with frozen random patch encoder; not 相元",
           "raw_pairwise": pair_stats(torch.stack(raw)),
           "patch_token_mean_pairwise": pair_stats(torch.stack(emb)),
           "patch_token_flat_pairwise": pair_stats(torch.stack(eflat)),
           "h_mean_pairwise": pair_stats(torch.stack(hmean)),
           "h_flat_pairwise": pair_stats(torch.stack(hflat))}
    open(os.path.join(HERE, "debug_8state_token_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
