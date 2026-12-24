# -*- coding: utf-8 -*-
"""Image world model v0: raw RGB + action -> same 20M field -> raw next-frame
pixel decoder. No event tokens / labels / token vocabulary. Tests whether the
action-conditioned world model beats the current-frame baseline on heldout."""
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
    f.occluded = bool(rng.integers(0, 2)); f.t = 0


def img_tensor(obs, dev):
    return torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0


def main(steps=200):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    enc = ImageEnc().to(dev)
    ae = torch.load(os.path.join(HERE, "runs", "image_encoder_ae_v0.pt"), map_location="cpu")
    enc.load_state_dict(ae["enc"])
    for p in enc.parameters():
        p.requires_grad_(False)
    act_emb = nn.Embedding(6, D).to(dev)
    field_to_img = nn.Linear(D, 3 * 32 * 32).to(dev)
    film_gamma = nn.Linear(D, D).to(dev)
    film_beta = nn.Linear(D, D).to(dev)
    params = list(model.parameters()) + list(act_emb.parameters()) + list(field_to_img.parameters()) + list(film_gamma.parameters()) + list(film_beta.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    f = ImageInteractionField(seed=1); rng = np.random.default_rng(20261224)

    def predict(obs, action):
        fe = F.normalize(enc(obs), dim=-1)
        ae = act_emb(torch.tensor([action], device=dev)); ae = ae / (ae.norm() + 1e-6)
        embs = fe + ae  # v1: action injected into every field token ([1,D] broadcasts)
        L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        h2 = h[-1] * (1 + film_gamma(ae)) + film_beta(ae)  # v2 FiLM action modulation
        return field_to_img(h2).view(1, 3, 32, 32)

    hist = []; t0 = time.time()
    for step in range(steps):
        randomize(f, rng); snap = f.snapshot(); obs = f.obs()
        a, b = 4, 1  # recolor vs occlude from the SAME raw state
        f.restore(snap); next_a, ea, _ = f.step(a)
        f.restore(snap); next_b, eb, _ = f.step(b)
        f.restore(snap)
        pa = predict(obs, a); pb = predict(obs, b)
        ta = img_tensor(next_a, dev); tb = img_tensor(next_b, dev)
        own_a = F.mse_loss(pa, ta); own_b = F.mse_loss(pb, tb)
        cross_a = F.mse_loss(pa, tb); cross_b = F.mse_loss(pb, ta)
        rank = F.relu(0.02 + own_a - cross_a) + F.relu(0.02 + own_b - cross_b)
        loss = own_a + own_b + 0.5 * rank
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hist.append({"step": step, "a": a, "b": b, "loss": round(float(loss.item()), 5),
                     "own": [round(float(own_a.item()), 5), round(float(own_b.item()), 5)],
                     "cross": [round(float(cross_a.item()), 5), round(float(cross_b.item()), 5)]})
        if step < 3 or step % 50 == 0:
            print(json.dumps(hist[-1], ensure_ascii=False), flush=True)

    model.eval(); enc.eval(); hrng = np.random.default_rng(777)
    ms_model = []; ms_base = []; cf = []
    with torch.no_grad():
        for i in range(20):
            randomize(f, hrng); snap = f.snapshot(); obs = f.obs()
            cur = img_tensor(obs, dev)
            a = int(hrng.integers(0, 5)); next_obs, ev, _ = f.step(a)
            tgt = img_tensor(next_obs, dev)
            ms_model.append(float(F.mse_loss(predict(obs, a), tgt).item()))
            ms_base.append(float(F.mse_loss(cur, tgt).item()))
            f.restore(snap)
            p4 = predict(obs, 4); p1 = predict(obs, 1)
            cf.append(float(F.mse_loss(p4, p1).item()))
    res = {"note": "image raw-pixel counterfactual pair loss v0; same state recolor vs occlude; no event tokens/labels; field scaffold only",
           "steps": steps, "final_loss": hist[-1]["loss"],
           "holdout_model_mse": round(float(np.mean(ms_model)), 5),
           "holdout_current_frame_baseline_mse": round(float(np.mean(ms_base)), 5),
           "counterfactual_same_snapshot_pred_diff": round(float(np.mean(cf)), 5),
           "elapsed_s": round(time.time() - t0, 1), "history": hist}
    torch.save({"model": model.state_dict(), "enc": enc.state_dict(), "act_emb": act_emb.state_dict(),
                "field_to_img": field_to_img.state_dict(), "film_gamma": film_gamma.state_dict(),
                "film_beta": film_beta.state_dict()}, os.path.join(HERE, "runs", "image_pixel_pair_v0.pt"))
    open(os.path.join(HERE, "image_pixel_pair_train_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "final_loss", "holdout_model_mse", "holdout_current_frame_baseline_mse", "counterfactual_same_snapshot_pred_diff", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
