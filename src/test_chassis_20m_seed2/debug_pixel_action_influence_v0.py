# -*- coding: utf-8 -*-
"""Diagnostic only: in image_pixel_next_v0, same fixed raw image, vary action;
does the decoder output change at all? Loads image_pixel_next_train_v0 pieces."""
import json, os, sys, torch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
import torch.nn as nn
import torch.nn.functional as F
from t3u_qvec_v5 import load_qvec
from image_interaction_field_v1 import ImageInteractionField
from image_pixel_next_train_v0 import ImageEnc, img_tensor, D


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    ck = torch.load(os.path.join(HERE, "runs", "image_pixel_next_v0.pt"), map_location="cpu")
    model.load_state_dict(ck["model"], strict=False)
    enc = ImageEnc().to(dev); enc.load_state_dict(ck["enc"]); enc.eval()
    act = nn.Embedding(6, D).to(dev); act.load_state_dict(ck["act_emb"])
    dec = nn.Linear(D, 3 * 32 * 32).to(dev); dec.load_state_dict(ck["field_to_img"])
    f = ImageInteractionField(seed=1); obs = f.obs()
    with torch.no_grad():
        cur = img_tensor(obs, dev)
        outs = {}
        for a in range(5):
            fe = F.normalize(enc(obs), dim=-1)
            ae = act(torch.tensor([a], device=dev)); ae = ae / (ae.norm() + 1e-6)
            embs = torch.cat([fe, ae], dim=0)
            ids = torch.zeros(embs.shape[0], dtype=torch.long, device=dev)
            types = torch.zeros_like(ids); pos = torch.arange(embs.shape[0], device=dev)
            h = model.backbone_h(ids, types, pos, type_zero=False, field_embs=embs)
            outs[a] = dec(h[-1]).view(1, 3, 32, 32)
    ac = {str(a): round(float(F.mse_loss(outs[a], outs[0]).item()), 5) for a in range(1, 5)}
    res = {"note": "diagnostic only: action influence in raw-pixel v0", "action_vs_0_mse": ac,
           "baseline_frame_mse": round(float(F.mse_loss(cur, outs[0]).item()), 5),
           "action_embedding_norm": round(float(act.weight.norm(dim=1).mean().item()), 4)}
    open(os.path.join(HERE, "debug_pixel_action_influence_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
