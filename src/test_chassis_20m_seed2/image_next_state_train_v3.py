# -*- coding: utf-8 -*-
"""Image rule field: learn action-conditioned NEXT-STATE in continuous field
space (not event tokens / labels). Raw 32x32 RGB + action -> 20M backbone ->
shared state predictor; target is the continuous encoding of the raw next frame.
Then check counterfactual: same snapshot, two actions -> different predicted
next-state embeddings. Field-level scaffold only; not 相元 yet."""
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
        return self.proj(self.conv(x).flatten(2).transpose(1, 2)[0])  # [4,D]


def obs_embs(enc, obs, dev):
    # enc is on dev; raw obs -> [4,D], no tokenization
    return enc(obs)


def randomize(f, rng):
    f.shape = int(rng.integers(0, 3)); f.color = int(rng.integers(0, 4))
    f.r = int(rng.integers(0, 5)); f.c = int(rng.integers(0, 5))
    f.occluded = bool(rng.integers(0, 2)); f.t = 0; f.last_event = "random"


def main(steps=100):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    enc = ImageEnc().to(dev)
    action_emb = nn.Embedding(6, D).to(dev)
    state_pred = nn.Linear(D, D).to(dev)
    params = list(model.parameters()) + list(enc.parameters()) + list(action_emb.parameters()) + list(state_pred.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    f = ImageInteractionField(seed=1)
    rng = np.random.default_rng(20261224)
    hist = []; t0 = time.time()
    # randomized initial state/action: prevent the field from saturating at one state
    for step in range(steps):
        randomize(f, rng)
        obs = f.obs()
        action = int(rng.integers(0, 5))
        next_obs, event, _ = f.step(action)
        fe = obs_embs(enc, obs, dev)
        ne = obs_embs(enc, next_obs, dev).detach()
        ae = action_emb(torch.tensor([action], device=dev))
        embs = torch.cat([fe, ae], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        pos = torch.arange(L, device=dev)
        h = model.backbone_h(ids, types, pos, type_zero=False, field_embs=embs)
        pred_delta = state_pred(h[-1])
        cur = fe.mean(0)
        tgt_delta = ne.mean(0) - cur
        pred_n = pred_delta / (pred_delta.norm() + 1e-6)
        tgt_n = tgt_delta / (tgt_delta.norm() + 1e-6)
        loss = F.mse_loss(pred_n, tgt_n) + 0.1 * F.mse_loss(pred_delta, tgt_delta)  # direction + small scale
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hist.append({"step": step, "action": action, "event": event,
                     "loss": round(float(loss.item()), 5)})
        if step < 4 or step % 20 == 0:
            print(json.dumps(hist[-1], ensure_ascii=False), flush=True)
    # counterfactual: same snapshot, occlude vs reveal; predicted next-state must differ
    f = ImageInteractionField(seed=1); randomize(f, rng); snap = f.snapshot()
    outs = {}
    for action in (0, 1, 2, 4):
        f.restore(snap); obs = f.obs(); next_obs, event, _ = f.step(action)
        fe = obs_embs(enc, obs, dev); ne = obs_embs(enc, next_obs, dev).detach()
        ae = action_emb(torch.tensor([action], device=dev))
        embs = torch.cat([fe, ae], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        pred_next = fe.mean(0) + state_pred(h[-1])
        outs[action] = {"event": event, "pred": pred_next.detach().cpu().numpy(), "actual": ne.mean(0).detach().cpu().numpy()}
    cf_mse = {str(a): round(float(np.mean((v["pred"] - v["actual"]) ** 2)), 5) for a, v in outs.items()}
    cf_diff = round(float(np.mean((outs[1]["pred"] - outs[0]["pred"]) ** 2)), 5)
    hold = []; hrng = np.random.default_rng(777)
    model.eval(); enc.eval()
    with torch.no_grad():
        for i in range(20):
            randomize(f, hrng); obs = f.obs(); a = int(hrng.integers(0, 5))
            next_obs, event, _ = f.step(a)
            fe = obs_embs(enc, obs, dev); ne = obs_embs(enc, next_obs, dev).detach()
            ae = action_emb(torch.tensor([a], device=dev)); embs = torch.cat([fe, ae], dim=0); L = embs.shape[0]
            ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
            h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
            pred_next = fe.mean(0) + state_pred(h[-1])
            hold.append(float(F.mse_loss(pred_next, ne.mean(0)).item()))
    hold_mse = round(float(np.mean(hold)), 5)
    torch.save({"model": model.state_dict(), "enc": enc.state_dict(), "action_emb": action_emb.state_dict(),
                "state_pred": state_pred.state_dict()}, os.path.join(HERE, "runs", "image_next_state_v3.pt"))
    res = {"note": "image action-conditioned next-state v3; normalized delta direction + small scale; random states/actions; heldout 20; no event tokens",
           "steps": steps, "history": hist, "final_loss": hist[-1]["loss"],
           "holdout_mse": hold_mse,
           "counterfactual_same_snapshot_pred_diff": cf_diff,
           "counterfactual_mse": cf_mse, "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "image_next_state_train_v3_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "final_loss", "holdout_mse", "counterfactual_same_snapshot_pred_diff", "counterfactual_mse", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
