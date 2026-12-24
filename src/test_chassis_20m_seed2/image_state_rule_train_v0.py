# -*- coding: utf-8 -*-
"""Image field next-WORLD-STATE rule training (continuous numeric world state,
not event tokens, not language labels). Raw RGB + action -> 20M backbone ->
shared linear state readout; target is the field's next numeric state
(shape, color, r, c, occluded), normalized. Includes holdout and counterfactual."""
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
D = 1280


class ImageEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 4, stride=4), nn.ReLU(),
                                  nn.Conv2d(32, 64, 4, stride=4), nn.ReLU())
        self.proj = nn.Linear(64, D)
    def forward(self, obs):
        x = torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(
            next(self.parameters()).device) / 255.0
        return self.proj(self.conv(x).flatten(2).transpose(1, 2)[0])


def state_vec(f):
    return np.array([f.shape / 2.0, f.color / 3.0, f.r / 4.0, f.c / 4.0, float(f.occluded)], dtype=np.float32)


def randomize(f, rng):
    f.shape = int(rng.integers(0, 3)); f.color = int(rng.integers(0, 4))
    f.r = int(rng.integers(0, 5)); f.c = int(rng.integers(0, 5))
    f.occluded = bool(rng.integers(0, 2)); f.t = 0


def main(steps=300):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    enc = ImageEnc().to(dev); action_emb = nn.Embedding(6, D).to(dev)
    state_head = nn.Linear(D, 5).to(dev)
    params = list(model.parameters()) + list(enc.parameters()) + list(action_emb.parameters()) + list(state_head.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    f = ImageInteractionField(seed=1); rng = np.random.default_rng(20261224)
    hist = []; t0 = time.time()

    def forward(obs, action):
        fe = enc(obs); ae = action_emb(torch.tensor([action], device=dev))
        embs = torch.cat([fe, ae], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        return state_head(h[-1])

    for step in range(steps):
        randomize(f, rng); obs = f.obs(); cur = state_vec(f)
        action = int(rng.integers(0, 5)); _, event, _ = f.step(action)
        tgt = torch.tensor(state_vec(f), device=dev)
        pred = forward(obs, action)
        loss = F.mse_loss(pred, tgt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hist.append({"step": step, "action": action, "event": event, "loss": round(float(loss.item()), 5)})
        if step < 3 or step % 50 == 0:
            print(json.dumps(hist[-1], ensure_ascii=False), flush=True)

    # heldout: 30 random states; compare action-conditioned prediction vs current-state baseline
    model.eval(); enc.eval(); hrng = np.random.default_rng(777)
    ms_model = []; ms_base = []; cf_diff = []
    with torch.no_grad():
        for i in range(30):
            randomize(f, hrng); snap = f.snapshot(); obs = f.obs(); cur = torch.tensor(state_vec(f), device=dev)
            a = int(hrng.integers(0, 5)); _, _, _ = f.step(a); tgt = torch.tensor(state_vec(f), device=dev)
            ms_model.append(float(F.mse_loss(forward(obs, a), tgt).item())); ms_base.append(float(F.mse_loss(cur, tgt).item()))
            f.restore(snap)
            p4 = forward(obs, 4).cpu().numpy(); p1 = forward(obs, 1).cpu().numpy()
            cf_diff.append(float(np.mean((p4 - p1) ** 2)))
    res = {"note": "image numeric next-world-state rule scaffold; raw RGB+action; not event tokens/language; no 相元 claim",
           "steps": steps, "final_loss": hist[-1]["loss"],
           "holdout_model_mse": round(float(np.mean(ms_model)), 5),
           "holdout_current_state_baseline_mse": round(float(np.mean(ms_base)), 5),
           "counterfactual_same_snapshot_pred_diff": round(float(np.mean(cf_diff)), 5),
           "elapsed_s": round(time.time() - t0, 1), "history": hist}
    torch.save({"model": model.state_dict(), "enc": enc.state_dict(), "action_emb": action_emb.state_dict(),
                "state_head": state_head.state_dict()}, os.path.join(HERE, "runs", "image_state_rule_v0.pt"))
    open(os.path.join(HERE, "image_state_rule_train_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "final_loss", "holdout_model_mse", "holdout_current_state_baseline_mse", "counterfactual_same_snapshot_pred_diff", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
