# -*- coding: utf-8 -*-
"""Native multimodal codebook v0: data-learned k-means codebooks for raw image
patches and raw audio frames. Not neural VQ; no captions; prototype only."""
import numpy as np


class KMeansCodebook:
    def __init__(self, k=16, seed=0):
        self.k = int(k); self.seed = int(seed); self.codebook = None

    def fit(self, X, iters=30):
        X = np.asarray(X, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), size=self.k, replace=len(X) < self.k)
        C = X[idx].copy()
        for _ in range(iters):
            d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = d.argmin(1)
            for j in range(self.k):
                m = lab == j
                if m.any():
                    C[j] = X[m].mean(0)
        self.codebook = C.astype(np.float32)
        return self

    def encode(self, X):
        X = np.asarray(X, dtype=np.float32)
        d = ((X[:, None, :] - self.codebook[None, :, :]) ** 2).sum(-1)
        return d.argmin(1).astype(np.int64)

    def decode(self, codes):
        return self.codebook[np.asarray(codes, dtype=np.int64)]

    def mse(self, X):
        X = np.asarray(X, dtype=np.float32)
        return float(((self.decode(self.encode(X)) - X) ** 2).mean())


def image_patches(img, patch=4):
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3: a = a.mean(2)
    a = (a - a.min()) / (a.max() - a.min() + 1e-8) - 0.5
    H, W = a.shape
    return np.stack([a[y:y + patch, x:x + patch].reshape(-1)
                     for y in range(0, H - patch + 1, patch)
                     for x in range(0, W - patch + 1, patch)])


def audio_frames(wave, frame_len=80):
    w = np.asarray(wave, dtype=np.float32)
    if w.ndim > 1: w = w.mean(0)
    w = w - w.mean()
    w = w / (np.sqrt((w ** 2).mean()) + 1e-8) * 0.5
    return np.stack([w[i:i + frame_len] for i in range(0, len(w) - frame_len + 1, frame_len)])


def encode_image(img, cb, patch=4):
    return [("image", "vq_patch", int(c)) for c in cb.encode(image_patches(img, patch))]


def encode_audio(wave, cb, frame_len=80):
    return [("audio", "vq_frame", int(c)) for c in cb.encode(audio_frames(wave, frame_len))]


def encode_video(frames, cb, patch=4):
    out = []; prev = None
    for fr in frames:
        a = np.asarray(fr, dtype=np.float32)
        if a.ndim == 3: a = a.mean(2)
        out.extend(("video", "vq_frame_patch", int(c))
                   for c in cb.encode(image_patches(a, patch)))
        if prev is not None:
            d = float(np.abs(a - prev).mean())
            out.append(("video", "motion", 0 if d < .03 else 1 if d < .10 else 2 if d < .25 else 3))
        prev = a
    return out
