# -*- coding: utf-8 -*-
"""Image next-state v4: action-contrastive continuous delta learning.
Same snapshot, two different actions (recolor vs occlude):
  - each branch must predict its own next raw-frame delta;
  - the correct branch's predicted delta must be closer to its target than the other branch's target.
No event tokens / labels / per-modality head. Scaffold only; not 相元."""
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


def randomize(f, rng):
    f.shape = int(rng.integers(0, 3)); f.color = int(rng.integers(0, 4))
    f.r = int(rng.integers(0, 5)); f.c = int(rng.integers(0, 5))
    f.occluded = bool(rng.integers(0, 2)); f.t = 0; f.last_event = "random"


def norm(x):
    return x / (x.norm() + 1e-6)


def main(steps=100):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    enc = ImageEnc().to(dev); action_emb = nn.Embedding(6, D).to(dev)
    ae = torch.load(os.path.join(HERE, "runs", "image_encoder_ae_v0.pt"), map_location="cpu")
    enc.load_state_dict(ae["enc"])
    state_pred = nn.Linear(D, 4 * D).to(dev)
    # v5 diagnostic: freeze the representation encoder so next-state targets do
    # not drift with it (v4 400-step oscillation suspected from moving targets).
    for p in enc.parameters():
        p.requires_grad_(False)
    params = list(model.parameters()) + list(action_emb.parameters()) + list(state_pred.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    f = ImageInteractionField(seed=1); rng = np.random.default_rng(20261224)
    hist = []; t0 = time.time()

    def encode_obs(obs):
        # v9: image field tokens had norm ~28; normalize per token to match
        # token-embedding scale before entering the 20M GRU.
        return F.normalize(enc(obs), dim=-1)

    def predict(obs, action):
        fe = encode_obs(obs)
        ae = action_emb(torch.tensor([action], device=dev))
        ae = ae / (ae.norm() + 1e-6)  # v7: action embedding was norm ~35.9; bound it
        embs = torch.cat([fe, ae], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        return fe, state_pred(h[-1]).view(4, D)  # preserve 4 spatial patch tokens

    for step in range(steps):
        randomize(f, rng); snap = f.snapshot(); obs = f.obs()
        a, b = (4, 1)  # recolor vs occlude
        f.restore(snap); next_a, ea, _ = f.step(a)
        f.restore(snap); next_b, eb, _ = f.step(b)
        f.restore(snap)
        cur = encode_obs(obs).detach()
        tgt_a = encode_obs(next_a).detach() - cur
        tgt_b = encode_obs(next_b).detach() - cur
        _, pred_a = predict(obs, a); _, pred_b = predict(obs, b)
        pa, pb, ta, tb = pred_a.reshape(-1), pred_b.reshape(-1), tgt_a.reshape(-1), tgt_b.reshape(-1)
        la = F.mse_loss(norm(pa), norm(ta)) + 0.1 * F.mse_loss(pa, ta)
        lb = F.mse_loss(norm(pb), norm(tb)) + 0.1 * F.mse_loss(pb, tb)
        cos_own_a = F.cosine_similarity(norm(pa), norm(ta), dim=0)
        cos_cross_a = F.cosine_similarity(norm(pa), norm(tb), dim=0)
        cos_own_b = F.cosine_similarity(norm(pb), norm(tb), dim=0)
        cos_cross_b = F.cosine_similarity(norm(pb), norm(ta), dim=0)
        rank = F.relu(0.3 - (cos_own_a - cos_cross_a)) + F.relu(0.3 - (cos_own_b - cos_cross_b))
        loss = la + lb + 0.5 * rank
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hist.append({"step": step, "a": a, "b": b, "loss": round(float(loss.item()), 5),
                     "cos_a": round(float(cos_own_a.item()), 4),
                     "cos_cross_a": round(float(cos_cross_a.item()), 4),
                     "cos_b": round(float(cos_own_b.item()), 4)})
        if step < 3 or step % 20 == 0:
            print(json.dumps(hist[-1], ensure_ascii=False), flush=True)

    # heldout / counterfactual: same random snapshot, compare predictions
    hold = []; hold_base = []; hrng = np.random.default_rng(777)
    model.eval(); enc.eval()
    with torch.no_grad():
        for i in range(20):
            randomize(f, hrng); snap = f.snapshot(); obs = f.obs()
            cur = encode_obs(obs)
            preds = {}; targets = {}
            for a in (4, 1):
                f.restore(snap); next_obs, ev, _ = f.step(a)
                p, d = predict(obs, a)
                preds[a] = (cur + d).cpu().numpy()
                targets[a] = encode_obs(next_obs).cpu().numpy()
            hold.append(float(np.mean((preds[4] - targets[4]) ** 2)))
            hold_base.append(float(np.mean((cur.cpu().numpy() - targets[4]) ** 2)))
    cf_diff = float(np.mean((preds[4] - preds[1]) ** 2))
    hold_mse = round(float(np.mean(hold)), 5)
    hold_base_mse = round(float(np.mean(hold_base)), 5)
    torch.save({"model": model.state_dict(), "enc": enc.state_dict(), "action_emb": action_emb.state_dict(),
                "state_pred": state_pred.state_dict()}, os.path.join(HERE, "runs", "image_next_state_v9.pt"))
    res = {"note": "image v9 per-patch next-state delta, AE encoder, normalized field tokens + action; no event tokens/labels; no 相元 claim",
           "steps": steps, "final_loss": hist[-1]["loss"], "final_cos_a": hist[-1]["cos_a"],
           "final_cos_cross_a": hist[-1]["cos_cross_a"], "holdout_mse": hold_mse,
           "holdout_current_state_baseline_mse": hold_base_mse,
           "counterfactual_same_snapshot_pred_diff": round(cf_diff, 5),
           "history": hist, "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "image_next_state_train_v9_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "final_loss", "final_cos_a", "final_cos_cross_a",
                                                    "holdout_mse", "holdout_current_state_baseline_mse",
                                                    "counterfactual_same_snapshot_pred_diff", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
