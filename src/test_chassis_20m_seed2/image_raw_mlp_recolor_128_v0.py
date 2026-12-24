# -*- coding: utf-8 -*-
"""Diagnostic: can a plain raw-pixel+action MLP fit the 8-state x 2-action
next-frame mapping? If yes, data is fit-able and the blocker is the current
encoder/decoder/field path. If no, check the task/optimization.
No labels/language; not 相元."""
import json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
from image_interaction_field_v1 import ImageInteractionField
from image_pixel_overfit_v0 import randomize, img_tensor


def one_state(f, seed):
    r = np.random.default_rng(seed); randomize(f, r); f.occluded = False
    snap = f.snapshot(); o = f.obs()
    f.restore(snap); n4, _, _ = f.step(4); ta = img_tensor(n4, "cpu")
    f.restore(snap); n1, _, _ = f.step(1); tb = img_tensor(n1, "cpu")
    f.restore(snap)
    return o, ta, tb


class RawMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * 32 * 32 + 6, 512), nn.ReLU(),
                                 nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 3 * 32 * 32))
    def forward(self, x, a):
        return self.net(torch.cat([x, a], dim=1)).view(-1, 3, 32, 32)


def main(steps=1000):
    torch.set_num_threads(6); dev = dml.device()
    tr = [one_state(ImageInteractionField(seed=1), 100 + i) for i in range(128)]
    ho = [one_state(ImageInteractionField(seed=1), 1000 + i) for i in range(32)]
    model = RawMLP().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    def prep(rows):
        X = []; A = []; Y = []
        for o, t4, t1 in rows:
            x = torch.tensor(o, dtype=torch.float32).permute(2, 0, 1).flatten() / 255.0
            for a, t in ((4, t4),):
                ah = torch.zeros(6); ah[a] = 1.0
                X.append(torch.cat([x, ah])); Y.append(t.flatten())
        return torch.stack(X).to(dev), torch.stack(Y).to(dev)
    Xtr, Ytr = prep(tr); Xho, Yho = prep(ho)
    t0 = time.time(); hist = []
    for step in range(steps):
        pred = model(Xtr, torch.zeros(Xtr.shape[0], 6, device=dev)) if False else None
        # action is already part of X (one-hot); use a zero dummy action slot
        pred = model(Xtr[:, :3072], Xtr[:, 3072:])
        loss = F.mse_loss(pred, Ytr.view(-1, 3, 32, 32))
        opt.zero_grad(); loss.backward(); opt.step()
        if step < 3 or step % 200 == 0:
            hist.append({"step": step, "loss": round(float(loss.item()), 5)}); print(hist[-1], flush=True)
    with torch.no_grad():
        ptr = model(Xtr[:, :3072], Xtr[:, 3072:]); pho = model(Xho[:, :3072], Xho[:, 3072:])
        tr_mse = float(F.mse_loss(ptr, Ytr.view(-1, 3, 32, 32)).item())
        ho_mse = float(F.mse_loss(pho, Yho.view(-1, 3, 32, 32)).item())
    res = {"note": "raw-pixel + one-hot recolor action MLP fit diagnostic; 128 train / 32 holdout states; not 相元", "steps": steps,
           "train_mse": round(tr_mse, 5), "holdout_mse": round(ho_mse, 5),
           "trivial_current_baseline": None, "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "image_raw_mlp_recolor_128_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1)); print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
