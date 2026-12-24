# -*- coding: utf-8 -*-
"""Diagnostic only: does the learned action embedding actually change the
20M field output for a fixed raw image? Loads image_next_state_v6 checkpoint."""
import json, os, sys, torch
import torch.nn as nn
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
from t3u_qvec_v5 import load_qvec
from image_interaction_field_v1 import ImageInteractionField
from image_next_state_train_v6 import ImageEnc, D


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    ck = torch.load(os.path.join(HERE, "runs", "image_next_state_v6.pt"), map_location="cpu")
    model.load_state_dict(ck["model"], strict=False)
    enc = ImageEnc().to(dev); enc.load_state_dict(ck["enc"]); enc.eval()
    act_emb = nn.Embedding(6, D).to(dev); act_emb.load_state_dict(ck["action_emb"])
    state_pred = nn.Linear(D, 4 * D).to(dev); state_pred.load_state_dict(ck["state_pred"])
    f = ImageInteractionField(seed=1); obs = f.obs()
    with torch.no_grad():
        fe = enc(obs)
        outs = {}
        for a in range(5):
            ae = act_emb(torch.tensor([a], device=dev))
            embs = torch.cat([fe, ae], dim=0); L = embs.shape[0]
            ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
            h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
            outs[a] = state_pred(h[-1]).view(4, D).cpu().numpy()
    ac = {str(a): round(float(np.mean((outs[a] - outs[0]) ** 2)), 5) for a in range(1, 5)}
    res = {"note": "action influence diagnostic only; same fixed image, vary action", "action_vs_0_mse": ac,
           "action_embedding_norm": round(float(act_emb.weight.norm(dim=1).mean().item()), 4),
           "output_norm": round(float(np.mean([np.mean(v ** 2) for v in outs.values()])), 5)}
    open(os.path.join(HERE, "debug_action_influence_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
