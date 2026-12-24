# -*- coding: utf-8 -*-
"""Music octave rule field v0: raw sine waves (no token vocabulary) -> same
pitch-class relation (ratio 0.5/1/2). Shared Conv1d audio field; toy; not 相元."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SR = 8000
N = 1600
SEEDS = [31, 32, 33]
OCT = (0.5, 1.0, 2.0)


def tone(f, phase=0.0):
    t = np.arange(N, dtype=np.float32) / SR
    w = 0.5 * np.sin(2 * np.pi * f * t + phase)
    return w.astype(np.float32)


def make_pair(rng, f_lo=110.0, f_hi=440.0, force_class=None):
    f1 = float(np.exp(rng.uniform(np.log(f_lo), np.log(f_hi))))
    if force_class is None:
        cls = int(rng.integers(0, 2))
    else:
        cls = int(force_class)
    if cls == 1:
        r = OCT[int(rng.integers(0, 3))]
        f2 = f1 * r
    else:
        while True:
            r = float(np.exp(rng.uniform(np.log(0.25), np.log(4.0))))
            if all(abs(r - o) > 0.08 for o in OCT):
                break
        f2 = f1 * r
    return tone(f1), tone(f2), int(cls)


def make_set(n, seed, f_lo=110.0, f_hi=440.0):
    rng = np.random.default_rng(seed)
    a = []; b = []; y = []
    for _ in range(n):
        x, z, c = make_pair(rng, f_lo, f_hi)
        a.append(x); b.append(z); y.append(c)
    return (torch.tensor(np.stack(a))[:, None, :],
            torch.tensor(np.stack(b))[:, None, :],
            torch.tensor(y, dtype=torch.long))


class ToneField(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=2, padding=4), nn.ReLU(),
            nn.Conv1d(16, 32, 9, stride=2, padding=4), nn.ReLU(),
            nn.Conv1d(32, 64, 9, stride=2, padding=4), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, a, b):
        ea = self.conv(a).flatten(1)
        eb = self.conv(b).flatten(1)
        return self.head(torch.cat([ea, eb, torch.abs(ea - eb), ea * eb], dim=1))


def main():
    tr = make_set(1600, 20261224)
    te = make_set(400, 20261225, 55.0, 880.0)
    shuf_idx = torch.randperm(len(te[2]), generator=torch.Generator().manual_seed(20261226))
    te_shuf_b = te[1][shuf_idx]
    out = {"note": "raw sine octave-equivalence field v1; 1600 train / 80 epochs; comparison features; no token vocab; toy; not L1/相元",
           "n_train": 1600, "n_test": 400, "test_f_range": "55-880 Hz (train 110-440); labels are ratio 0.5/1/2 vs non-octave",
           "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ToneField()
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        for epoch in range(80):
            model.train()
            perm = np.random.default_rng(seed + epoch).permutation(len(tr[2]))
            for i in range(0, len(tr[2]), 64):
                idx = perm[i:i + 64]
                loss = F.cross_entropy(model(tr[0][idx], tr[1][idx]), tr[2][idx])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            full = float((model(te[0], te[1]).argmax(-1) == te[2]).float().mean())
            zero = float((model(torch.zeros_like(te[0]), torch.zeros_like(te[1])).argmax(-1) == te[2]).float().mean())
            shuf = float((model(te[0], te_shuf_b).argmax(-1) == te[2]).float().mean())
        out["seeds"][str(seed)] = {"full": full, "zero_audio": zero, "shuffled_second_tone": shuf,
                                   "params": sum(p.numel() for p in model.parameters())}
    for k in ("full", "zero_audio", "shuffled_second_tone"):
        out["mean_" + k] = float(np.mean([out["seeds"][str(s)][k] for s in SEEDS]))
    open(os.path.join(HERE, "music_octave_field_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
