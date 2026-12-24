# -*- coding: utf-8 -*-
"""Event readout probe: are the contrastive field embeddings informative about
the world-feedback event? Balanced 240 scenes; features = [scene field vector
(176-token pre-field encoded by contrastive v1), or action one-hot, or both];
train a small MLP to predict the event (world feedback). No manual labels;
no slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_learn_train_v0 import make_field
from field_contrastive_v0 import Encoder
from field_contrastive_v1 import collect_obs
from field_trajectory_event_v1 import scene, TARGETS, EVENT_CODES

D = 64
CLASSES = sorted(EVENT_CODES)


class Probe(nn.Module):
    def __init__(self, din, ncls=7):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 64), nn.ReLU(), nn.Linear(64, ncls))

    def forward(self, x):
        return self.net(x)


def run_probe(X, y, name, seed=0):
    torch.manual_seed(seed)
    perm = torch.randperm(len(X))
    tr, te = perm[:200], perm[200:]
    model = Probe(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, 200, 16):
            idx = tr[i:i + 16]
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        acc = float((model(X[te]).argmax(-1) == y[te]).float().mean())
    return {"name": name, "din": int(X.shape[1]), "test_accuracy": acc}


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    Xk = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(Xk, iters=30)
    enc = Encoder()
    enc.load_state_dict(torch.load(os.path.join(HERE, "field_contrastive_v1.pt"),
                                   map_location="cpu", weights_only=True))
    enc.eval()
    rng = np.random.default_rng(20261300)
    scenes = []
    for target in TARGETS:
        for _ in range(30):
            scenes.append(scene(target, rng))
    labs = torch.tensor([CLASSES.index(ev) for _, _, ev in scenes], dtype=torch.long)
    fields = [make_field(obs, rules, cb) for obs, _, _ in scenes]
    zs = []
    with torch.no_grad():
        for fld in fields:
            ids, mids = fld.to_tensors()
            zs.append(enc(ids, mids))
    z = torch.cat(zs, dim=0)
    a = F.one_hot(torch.tensor([act for _, act, _ in scenes], dtype=torch.long), 5).float()
    out = {"note": "event readout probe; events are world feedback; no manual labels; "
                   "contrastive encoder frozen; no slow loop; not L1/paper",
           "event_counts": {c: int(sum(1 for _, _, ev in scenes if ev == c)) for c in CLASSES},
           "results": {
               "action_only": run_probe(a, labs, "action_only", 1),
               "image_only": run_probe(z, labs, "image_only", 2),
               "both": run_probe(torch.cat([z, a], 1), labs, "both", 3),
           }}
    open(os.path.join(HERE, "field_event_probe_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
