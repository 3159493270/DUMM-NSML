# -*- coding: utf-8 -*-
"""Check whether action changes the 20M GRU final hidden h[-1] or only the
decoder suppresses it. Loads pixel v1 checkpoint."""
import json, os, sys, torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
from t3u_qvec_v5 import load_qvec
from image_interaction_field_v1 import ImageInteractionField
from image_pixel_next_train_v0 import ImageEnc, img_tensor, D


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    ck = torch.load(os.path.join(HERE, "runs", "image_pixel_next_v1.pt"), map_location="cpu")
    model.load_state_dict(ck["model"], strict=False)
    enc = ImageEnc().to(dev); enc.load_state_dict(ck["enc"]); enc.eval()
    act = nn.Embedding(6, D).to(dev); act.load_state_dict(ck["act_emb"])
    dec = nn.Linear(D, 3 * 32 * 32).to(dev); dec.load_state_dict(ck["field_to_img"])
    f = ImageInteractionField(seed=1); obs = f.obs(); cur = img_tensor(obs, dev)
    with torch.no_grad():
        houts = {}; pouts = {}
        for a in range(5):
            fe = F.normalize(enc(obs), dim=-1)
            ae = act(torch.tensor([a], device=dev)); ae = ae / (ae.norm() + 1e-6)
            embs = fe + ae; L = embs.shape[0]
            ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
            h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
            houts[a] = h[-1].cpu().numpy(); pouts[a] = dec(h[-1]).view(1, 3, 32, 32)
    hm = {str(a): round(float(((houts[a] - houts[0]) ** 2).mean()), 5) for a in range(1, 5)}
    pm = {str(a): round(float(F.mse_loss(pouts[a], pouts[0]).item()), 5) for a in range(1, 5)}
    res = {"note": "diagnostic only: h[-1] vs decoder output action sensitivity",
           "h_action_vs_0_mse": hm, "pixel_action_vs_0_mse": pm,
           "h_norm": round(float((houts[0] ** 2).mean()), 5),
           "decoder_vs_current_mse": round(float(F.mse_loss(cur, pouts[0]).item()), 5)}
    open(os.path.join(HERE, "debug_h_action_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
