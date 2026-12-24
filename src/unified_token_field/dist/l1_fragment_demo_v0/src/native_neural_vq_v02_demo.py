# -*- coding: utf-8 -*-
"""Neural VQ-AE v0.2: soft assignment + larger latent/hidden + dead reset.
Real CG/music/video; 3 seeds; no caption/teacher; codebook only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import image_patches, audio_frames
import native_vq_real_video_demo as rv
import native_vq_real_demo as rd

SEEDS = [20261401, 20261402, 20261403]


class SoftVQAE(nn.Module):
    def __init__(self, dim, hidden=128, latent=16, k=16, tau=0.5):
        super().__init__()
        self.tau = tau
        self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.codebook = nn.Embedding(k, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def distances(self, z):
        return ((z[:, None, :] - self.codebook.weight[None, :, :]) ** 2).mean(-1)

    def encode_idx(self, x):
        z = self.enc(x)
        return self.distances(z).argmin(1), z

    def forward(self, x):
        z = self.enc(x)
        d = self.distances(z)
        probs = F.softmax(-d / self.tau, dim=-1)
        q = probs @ self.codebook.weight
        zq = z + (q - z).detach()
        xhat = self.dec(zq)
        rec = F.mse_loss(xhat, x)
        commit = F.mse_loss(z, q.detach())
        return xhat, rec + 0.25 * commit, probs.argmax(-1), rec.detach()


def train_vq_v02(Xtr, Xte, dim, seed, hidden=128, latent=16, steps=1200, batch=256, lr=3e-4):
    torch.manual_seed(seed); torch.set_num_threads(4)
    model = SoftVQAE(dim, hidden, latent, 16, 0.5)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); Xte_t = torch.tensor(Xte, dtype=torch.float32)
    losses = []; dead_resets = 0; nan = False
    for step in range(steps):
        idx = torch.randint(0, len(Xtr_t), (min(batch, len(Xtr_t)),))
        xb = Xtr_t[idx]
        xhat, loss, codes, rec = model(xb)
        if not torch.isfinite(loss): nan = True; break
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if step % 50 == 49:
            with torch.no_grad():
                used = set(codes.tolist())
                dead = [k for k in range(16) if k not in used]
                if dead:
                    z = model.enc(xb)
                    for d in dead:
                        model.codebook.weight[d].copy_(z[torch.randint(0, len(z), (1,)).item()] + 0.01 * torch.randn_like(z[0]))
                    dead_resets += len(dead)
    model.eval()
    with torch.no_grad():
        codes, _ = model.encode_idx(Xte_t)
        q = model.codebook(codes)
        te_rec = float(F.mse_loss(model.dec(q), Xte_t))
    return model, {"seed": seed, "nan": nan, "steps": len(losses),
                   "train_loss_first": round(losses[0], 6) if losses else None,
                   "train_loss_last": round(losses[-1], 6) if losses else None,
                   "holdout_mse": round(te_rec, 6),
                   "codes_used_holdout": int(len(set(codes.tolist()))),
                   "dead_resets": int(dead_resets)}


def main():
    t0 = time.time()
    imgs = [rd.load_gray(os.path.join(rv.IMG_DIR, "CG%02d-%s.png" % (i, s)), 128)
            for i, s in [(1, "出村-火塘与山口"), (2, "洞里的龙"), (3, "你终于来了"),
                         (4, "剑落如钟"), (5, "金子会说话"), (6, "钟再响")]]
    itr = np.concatenate([image_patches(x) for x in imgs[:4]], 0)
    ite = np.concatenate([image_patches(x) for x in imgs[4:]], 0)
    w1, sr1 = rd.load_wav(os.path.join(rv.AUD_DIR, "v01_tune_印象曲_小暴君.wav"))
    w2, sr2 = rd.load_wav(os.path.join(rv.AUD_DIR, "v01_tune_情歌-手搓版.wav"))
    a1 = w1[::max(1, sr1 // 11025)]; a2 = w2[::max(1, sr2 // 11025)]
    atr = audio_frames(a1, frame_len=110); ate = audio_frames(a2, frame_len=110)
    vtr_img = rv.load_frames(os.path.join(rv.VID_DIR, "preview", "vol1-50s-preview.mp4"), 40, 64)
    vte_img = rv.load_frames(os.path.join(rv.VID_DIR, "full", "vol2-600s-animatic.mp4"), 20, 64)
    vtr = np.concatenate([image_patches(x) for x in vtr_img], 0)
    vte = np.concatenate([image_patches(x) for x in vte_img], 0)
    res = {"prereg": "native_neural_vq_v02_preregistration.md", "seeds": SEEDS,
           "status": "codebook smoke only; soft VQ-AE v0.2 on real CG/music/video; no caption/teacher; no capability",
           "v0_negative_preserved": "native_neural_vq_results.json",
           "v01_result_preserved": "native_neural_vq_v01_results.json",
           "v01_mean_holdout_mse": {"image": 0.002730, "audio": 0.209462, "video": 0.003705},
           "kmeans_baseline_holdout_mse": {"image": 0.002117, "audio": 0.116854, "video": 0.003056},
           "runs": {}, "passed": False}
    for name, tr, te, dim, hidden, latent, batch in [
        ("image", itr, ite, 16, 128, 16, 256),
        ("audio", atr, ate, 110, 128, 32, 128),
        ("video", vtr, vte, 16, 128, 16, 256)]:
        res["runs"][name] = []
        for seed in SEEDS:
            model, row = train_vq_v02(tr, te, dim, seed, hidden, latent, 1200, batch, 3e-4)
            res["runs"][name].append(row)
            print(name, row, flush=True)
    for name in ("image", "audio", "video"):
        rs = res["runs"][name]
        res["mean_codes_" + name] = round(float(np.mean([r["codes_used_holdout"] for r in rs])), 2)
        res["mean_mse_" + name] = round(float(np.mean([r["holdout_mse"] for r in rs])), 6)
    res["passed"] = bool(all(res["mean_codes_" + n] >= 8 and res["mean_mse_" + n] <= res["v01_mean_holdout_mse"][n]
                             for n in ("image", "audio", "video")))
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v0.2 soft VQ (tau=.5) + larger hidden/latent + 1200 steps + dead reset; 3 seeds; K=16; "
                   "real CG/music/video; pass = codes>=8 and mean MSE <= v0.1; kmeans still reported; no release.")
    open(os.path.join(HERE, "native_neural_vq_v02_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
