# -*- coding: utf-8 -*-
"""Continuous native-field token interface smoke on the same 20M T3UQVec.
Raw 32x32 RGB -> learned Conv2d field tokens [L,d] -> backbone_h(field_embs=...)
+ shared class_head. No discrete image-token bridge; no new per-modality head.
This is an INTERFACE smoke only (loss = logits sum; no task training/result)."""
import json, os, sys, time, torch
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


class ImageFieldEncoder(nn.Module):
    def __init__(self, d=1280):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=4), nn.ReLU(),
        )
        self.proj = nn.Linear(64, d)

    def forward(self, obs):
        # obs: [1,3,32,32] float
        x = self.conv(obs)               # [1,64,2,2]
        x = x.flatten(2).transpose(1, 2)[0]  # [L,64]
        return self.proj(x)              # [L,d], continuous native field tokens


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    enc = ImageFieldEncoder().to(dev)
    opt = torch.optim.Adam(list(model.parameters()) + list(enc.parameters()), lr=1e-4)
    fld = ImageInteractionField(seed=1)
    t0 = time.time(); hist = []
    for step in range(3):
        obs, event, info = fld.step(step % 2)  # raw obs + action/feedback; no label needed for interface
        x = torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0
        fe = enc(x)
        L = fe.shape[0] + 1
        embs = torch.cat([fe, torch.zeros(1, 1280, device=dev)], dim=0)
        ids = torch.zeros(L, dtype=torch.long, device=dev)
        types = torch.zeros(L, dtype=torch.long, device=dev)
        pos = torch.arange(L, device=dev)
        h = model.backbone_h(ids, types, pos, type_zero=False, field_embs=embs)
        logits = model.class_head(h[-1].unsqueeze(0))[:, :2]
        loss = logits.sum()
        opt.zero_grad(); loss.backward()
        finite = bool(torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in enc.parameters()))
        hist.append({"step": step, "event": event, "field_tokens": int(fe.shape[0]),
                     "loss": round(float(loss.item()), 4), "finite": finite})
        print(json.dumps(hist[-1], ensure_ascii=False), flush=True)
    torch.save({"model": model.state_dict(), "encoder": enc.state_dict()},
               os.path.join(HERE, "runs", "continuous_bridge_smoke_v0.pt"))
    res = {"note": "same-20M continuous native field token interface smoke: raw RGB conv tokens -> backbone_h(field_embs) -> shared class_head; not task training/not 相元",
           "history": hist, "elapsed_s": round(time.time() - t0, 1),
           "encoder_params": sum(p.numel() for p in enc.parameters())}
    open(os.path.join(HERE, "continuous_field_bridge_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
