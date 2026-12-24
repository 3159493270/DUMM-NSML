# -*- coding: utf-8 -*-
"""Full-batch diagnostic: 16 raw 8x8 RGB patches + one-hot action -> MLP,
all 16 (8 states x 2 actions) together. Tests whether the 16-patch
representation+action+decoder can fit the data at all. Not 相元."""
import json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
from t3u_qvec_v5 import load_qvec
from t3a_shared_field_pilot import _sin_pe
from image_interaction_field_v1 import ImageInteractionField
from image_pixel_overfit_v0 import randomize, img_tensor
D = 1280


def one_state(f, seed):
    r = np.random.default_rng(seed); randomize(f, r); f.occluded = False
    snap = f.snapshot(); o = f.obs()
    f.restore(snap); n4, _, _ = f.step(4); ta = img_tensor(n4, "cpu")[0]
    f.restore(snap); n1, _, _ = f.step(1); tb = img_tensor(n1, "cpu")[0]
    f.restore(snap)
    return o, ta, tb


class PatchBatch(nn.Module):
    def __init__(self):
        super().__init__(); self.proj = nn.Linear(8 * 8 * 3, D)
    def forward(self, x):
        B = x.shape[0]
        p = x.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5).reshape(B, 16, -1)
        return self.proj(p)


def main(steps=1000):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    tr = [one_state(ImageInteractionField(seed=1), 100 + i) for i in range(32)]
    ho = [one_state(ImageInteractionField(seed=1), 1000 + i) for i in range(12)]
    def prep(rows):
        X = []; Y = []; A = []
        for o, t4, t1 in rows:
            x = torch.tensor(o, dtype=torch.float32).permute(2, 0, 1) / 255.0
            a = torch.zeros(6); a[4] = 1.0
            X.append(x); A.append(a); Y.append(t4)
            a = torch.zeros(6); a[1] = 1.0
            X.append(x); A.append(a); Y.append(t1)
        return torch.stack(X).to(dev), torch.stack(A).to(dev), torch.stack(Y).to(dev)
    Xtr, Atr, Ytr = prep(tr); Xho, Aho, Yho = prep(ho)
    enc = PatchBatch().to(dev)
    film_gamma = nn.Linear(6, D).to(dev); film_beta = nn.Linear(6, D).to(dev)
    def make_head():
        return nn.Sequential(nn.Linear(16 * D, 512), nn.ReLU(), nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 3 * 32 * 32)).to(dev)
    dec4 = make_head(); dec1 = make_head()
    params = list(model.parameters()) + list(enc.parameters()) + list(film_gamma.parameters()) + list(film_beta.parameters()) + list(dec4.parameters()) + list(dec1.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    def fwd(x, a):
        B = x.shape[0]
        fe = enc(x)
        ae = torch.zeros(B, D, device=dev)
        ae[torch.arange(B, device=dev), a.argmax(dim=1)] = 10.0
        embs = fe + ae.unsqueeze(1)
        types = torch.zeros(B, 16, dtype=torch.long, device=dev)
        xseq = embs + model.type_embed(types) + _sin_pe(16, D, dev)
        h, _ = model.gru(xseq)
        g = film_gamma(a).unsqueeze(1); b = film_beta(a).unsqueeze(1)
        z = (h * (1 + g) + b).reshape(B, -1)
        out4 = dec4(z).view(B, 3, 32, 32); out1 = dec1(z).view(B, 3, 32, 32)
        is4 = (a.argmax(dim=1) == 4).view(B, 1, 1, 1)
        return torch.where(is4, out4, out1)
    t0 = time.time(); hist = []
    for step in range(steps):
        pred = fwd(Xtr, Atr)
        loss = F.mse_loss(pred, Ytr)
        opt.zero_grad(); loss.backward(); opt.step()
        if step < 3 or step % 200 == 0:
            hist.append({"step": step, "loss": round(float(loss.item()), 5)}); print(hist[-1], flush=True)
    with torch.no_grad():
        tr_mse = float(F.mse_loss(fwd(Xtr, Atr), Ytr).item())
        ho_mse = float(F.mse_loss(fwd(Xho, Aho), Yho).item())
        base_mse = float(F.mse_loss(Xho, Yho).item())
        ph = fwd(Xho, Aho); cf_diff = float(F.mse_loss(ph[0::2], ph[1::2]).item())
        A_zero = torch.zeros_like(Aho)
        A_rev = torch.roll(Aho, 1, 0)
        A4 = torch.zeros_like(Aho); A4[:, 4] = 1.0
        A1 = torch.zeros_like(Aho); A1[:, 1] = 1.0
        shuf_mse = float(F.mse_loss(fwd(Xho, A_rev), Yho).item())
        none_mse = float(F.mse_loss(fwd(Xho, A_zero), Yho).item())
        all4_mse = float(F.mse_loss(fwd(Xho, A4), Yho).item())
        all1_mse = float(F.mse_loss(fwd(Xho, A1), Yho).item())
        mse_a4 = float(F.mse_loss(ph[0::2], Yho[0::2]).item())
        mse_a1 = float(F.mse_loss(ph[1::2], Yho[1::2]).item())
        base_a4 = float(F.mse_loss(Xho[0::2], Yho[0::2]).item())
        base_a1 = float(F.mse_loss(Xho[1::2], Yho[1::2]).item())
    res = {"note": "full-batch raw 16-patch + one-hot action -> 20M field + action-specific dual decoder heads; 32 states x 2 actions; not 相元",
           "steps": steps, "train_mse": round(tr_mse, 6), "holdout_mse": round(ho_mse, 6),
           "holdout_current_frame_baseline_mse": round(base_mse, 6),
           "holdout_counterfactual_pred_diff": round(cf_diff, 6),
           "holdout_action_shuffled_mse": round(shuf_mse, 6),
           "holdout_no_action_mse": round(none_mse, 6),
           "holdout_all_recolor_mse": round(all4_mse, 6),
           "holdout_all_occlude_mse": round(all1_mse, 6),
           "holdout_action4_mse": round(mse_a4, 6), "holdout_action1_mse": round(mse_a1, 6),
           "holdout_current_baseline_action4": round(base_a4, 6),
           "holdout_current_baseline_action1": round(base_a1, 6),
           "elapsed_s": round(time.time() - t0, 1), "history": hist}
    open(os.path.join(HERE, "image_patch_batch_32_heads_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1)); print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
