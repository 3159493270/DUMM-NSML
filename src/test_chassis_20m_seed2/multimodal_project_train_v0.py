# -*- coding: utf-8 -*-
"""First multi-project rule-field stream on the SAME 20M T3UQVec:
raw image (occlusion/move/recolor field) + raw music waveform (octave/detune/
beat field) -> continuous native field tokens -> one shared backbone ->
ONE shared token head predicts the world event token (not a per-modality head).
No hand quantization of observations; event tokens are outputs, not inputs.
This is a training scaffold; no heldout/counterfactual validation yet."""
import json, os, sys, time, torch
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
from music_interaction_field_v1 import MusicInteractionField

D = 1280
EVENTS = ["no_change", "occluded", "revealed", "moved", "edge_blocked", "recolored",
          "octave_up", "octave_down", "octave_blocked", "detuned", "detune_blocked",
          "transposed", "transpose_blocked", "beat_on", "beat_off"]
EVENT_ID = {e: 400 + i for i, e in enumerate(EVENTS)}


class ImageEncoder(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 4, stride=4), nn.ReLU(),
                                  nn.Conv2d(32, 64, 4, stride=4), nn.ReLU())
        self.proj = nn.Linear(64, d)
    def forward(self, obs):
        x = self.conv(obs)                    # [1,64,2,2]
        return self.proj(x.flatten(2).transpose(1, 2)[0])


class MusicEncoder(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 31, stride=16, padding=15), nn.ReLU(),
            nn.Conv1d(32, 64, 15, stride=8, padding=7), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.proj = nn.Linear(64, d)
    def forward(self, wav):
        x = self.conv(wav)                    # [1,64,4]
        x = x[0].transpose(0, 1)              # [4,64]
        return self.proj(x)


def main(steps=40):
    torch.set_num_threads(6); dev = dml.device()
    N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    img_enc = ImageEncoder().to(dev); mus_enc = MusicEncoder().to(dev)
    act_emb = nn.Embedding(6, D).to(dev)
    opt = torch.optim.Adam(list(model.parameters()) + list(img_enc.parameters()) +
                           list(mus_enc.parameters()) + list(act_emb.parameters()), lr=1e-4)
    imgf = ImageInteractionField(seed=1); musf = MusicInteractionField()
    hist = []; t0 = time.time()
    for step in range(steps):
        which = step % 2
        if which == 0:
            action = step % 5
            obs, event, _ = imgf.step(action)
            x = torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0
            fe = img_enc(x)
        else:
            action = (step // 2) % 6
            obs, event, _ = musf.step(action)
            wav = torch.tensor(obs, dtype=torch.float32).view(1, 1, -1).to(dev)
            fe = mus_enc(wav)
        ae = act_emb(torch.tensor([action], device=dev))
        embs = torch.cat([fe, ae], dim=0)
        L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev)
        types = torch.zeros(L, dtype=torch.long, device=dev)
        pos = torch.arange(L, device=dev)
        h = model.backbone_h(ids, types, pos, type_zero=False, field_embs=embs)
        logits = model.head(h[-1].unsqueeze(0))
        target = torch.tensor([EVENT_ID[event]], dtype=torch.long, device=dev)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        pred = int(logits.argmax(-1).item())
        rec = {"step": step, "project": "image" if which == 0 else "music",
               "action": action, "event": event, "event_id": EVENT_ID[event],
               "loss": round(float(loss.item()), 4),
               "pred": pred, "match": pred == EVENT_ID[event]}
        hist.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
    torch.save({"model": model.state_dict(), "img_enc": img_enc.state_dict(),
                "mus_enc": mus_enc.state_dict(), "act_emb": act_emb.state_dict()},
               os.path.join(HERE, "runs", "multiproject_train_v0.pt"))
    res = {"note": "same-20M two-project continuous field stream scaffold: raw image+music interaction fields, shared backbone, shared token head event output; no heldout/counterfactual validation yet",
           "steps": steps, "history": hist,
           "train_match_mean": round(float(np.mean([h["match"] for h in hist])), 4),
           "image_params": sum(p.numel() for p in img_enc.parameters()),
           "music_params": sum(p.numel() for p in mus_enc.parameters()),
           "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "multimodal_project_train_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "train_match_mean", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
