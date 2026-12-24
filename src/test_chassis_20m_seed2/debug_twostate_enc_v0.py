# -*- coding: utf-8 -*-
"""Diagnostic: are the two training states actually different in raw pixels,
the frozen AE embedding, and the 20M final field state?"""
import json, os, sys, torch
import torch.nn as nn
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
from image_pixel_twostate_fullbatch_v0 import ImageEnc, D, randomize


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    ck = torch.load(os.path.join(HERE, "runs", "image_pixel_twostate_fullbatch_v0.pt"), map_location="cpu")
    model.load_state_dict(ck["model"], strict=False)
    enc = ImageEnc().to(dev); enc.load_state_dict(ck["enc"]); enc.eval()
    f = ImageInteractionField(seed=1); rows = []
    with torch.no_grad():
        for seed in (100, 101):
            r = np.random.default_rng(seed); randomize(f, r); f.occluded = False
            o = f.obs(); t = torch.tensor(o, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0
            fe = F.normalize(enc(o), dim=-1)
            ae = torch.zeros(1, D, device=dev); ae[0, 4] = 10.0
            embs = fe + ae; L = embs.shape[0]
            ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
            h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
            rows.append((t, fe, h[-1]))
    res = {"note": "two-state diagnostic only", "state0_vs_state1": {
        "pixel_mse": round(float(F.mse_loss(rows[0][0], rows[1][0]).item()), 5),
        "encoder_emb_mse": round(float(F.mse_loss(rows[0][1], rows[1][1]).item()), 6),
        "h_last_mse": round(float(F.mse_loss(rows[0][2], rows[1][2]).item()), 6),
        "h_norm_mean": round(float((rows[0][2].norm() + rows[1][2].norm()).item() / 2), 5)}}
    open(os.path.join(HERE, "debug_twostate_enc_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
