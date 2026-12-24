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


class PatchEnc(nn.Module):
    """16 raw 8x8 RGB patch tokens -> D; no hand downsampling/quantization."""
    def __init__(self):
        super().__init__(); self.proj = nn.Linear(8 * 8 * 3, D)
    def forward(self, obs):
        x = torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(
            next(self.parameters()).device) / 255.0
        p = x.unfold(2, 8, 8).unfold(3, 8, 8)          # [1,3,4,4,8,8]
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(16, -1)
        return self.proj(p)                             # [16,D]


def randomize(f, rng):
    f.shape = int(rng.integers(0, 3)); f.color = int(rng.integers(0, 4))
    f.r = int(rng.integers(0, 5)); f.c = int(rng.integers(0, 5))
    f.occluded = bool(rng.integers(0, 2)); f.t = 0


def img_tensor(obs, dev):
    return torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0


def main(steps=200):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    enc = PatchEnc().to(dev)
    for p in enc.parameters():
        p.requires_grad_(False)  # frozen random raw-patch projection: no encoder collapse
    act_emb = nn.Embedding(6, D).to(dev)
    field_to_img = nn.Sequential(nn.Linear(D, 512), nn.ReLU(), nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 3 * 32 * 32)).to(dev)
    film_gamma = nn.Linear(D, D).to(dev)
    film_beta = nn.Linear(D, D).to(dev)
    params = list(model.parameters()) + list(act_emb.parameters()) + list(field_to_img.parameters()) + list(film_gamma.parameters()) + list(film_beta.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    f = ImageInteractionField(seed=1); rng = np.random.default_rng(20261224)

    def predict(obs, action):
        fe = F.normalize(enc(obs), dim=-1)
        ae = torch.zeros(1, D, device=dev); ae[0, action] = 10.0  # v5 one-hot native action, no learned common component
        embs = fe + ae  # action injected into every field token ([1,D] broadcasts)
        L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        h2 = h.mean(dim=0) * (1 + film_gamma(ae)) + film_beta(ae)
        return field_to_img(h2).view(1, 3, 32, 32)

    def one_state(seed):
        r = np.random.default_rng(seed); randomize(f, r); f.occluded = False
        snap = f.snapshot(); o = f.obs()
        f.restore(snap); n4, _, _ = f.step(4); ta = img_tensor(n4, dev)
        f.restore(snap); n1, _, _ = f.step(1); tb = img_tensor(n1, dev)
        f.restore(snap)
        return o, ta, tb
    train = [one_state(100 + i) for i in range(8)]
    hold = [one_state(1000 + i) for i in range(12)]

    hist = []; t0 = time.time()
    for step in range(steps):
        obs, tgt4, tgt1 = train[step % len(train)]
        action = 4 if step % 2 == 0 else 1
        tgt = tgt4 if action == 4 else tgt1
        pred = predict(obs, action)
        loss = F.mse_loss(pred, tgt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hist.append({"step": step, "action": action, "loss": round(float(loss.item()), 5)})
        if step < 3 or step % 50 == 0:
            print(json.dumps(hist[-1], ensure_ascii=False), flush=True)

    model.eval(); enc.eval()
    def eval_rows(rows):
        ms = []; cf = []
        with torch.no_grad():
            for o, t4, t1 in rows:
                p4 = predict(o, 4); p1 = predict(o, 1)
                ms += [float(F.mse_loss(p4, t4).item()), float(F.mse_loss(p1, t1).item())]
                cf.append(float(F.mse_loss(p4, p1).item()))
        return ms, cf
    tr_ms, tr_cf = eval_rows(train); ho_ms, ho_cf = eval_rows(hold)
    res = {"note": "frozen random raw 8x8 16-patch projection + 20M mean-pool + MLP decoder: 8 train states x 2 actions, 12 heldout; not 相元",
           "steps": steps, "final_loss": hist[-1]["loss"],
           "train_mse": round(float(np.mean(tr_ms)), 5), "train_cf_diff": round(float(np.mean(tr_cf)), 5),
           "holdout_mse": round(float(np.mean(ho_ms)), 5), "holdout_cf_diff": round(float(np.mean(ho_cf)), 5),
           "elapsed_s": round(time.time() - t0, 1), "history": hist}
    torch.save({"model": model.state_dict(), "enc": enc.state_dict(), "act_emb": act_emb.state_dict(),
                "field_to_img": field_to_img.state_dict(), "film_gamma": film_gamma.state_dict(),
                "film_beta": film_beta.state_dict()}, os.path.join(HERE, "runs", "image_patch_fixedenc_multistate_v0.pt"))
    open(os.path.join(HERE, "image_patch_fixedenc_multistate_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "final_loss", "train_mse", "train_cf_diff", "holdout_mse", "holdout_cf_diff", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
