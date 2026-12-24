# -*- coding: utf-8 -*-
"""Raw perception + action + world feedback in one continuous field.
No k-means image token IDs, no candidate-rule symbol table, no hand-written rules.
Conv patch encoder -> continuous patch tokens + action token -> shared attention
-> 10 world-event classes. Toy; not L1/相元; no slow loop."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field_event_curriculum_v1 import make_data
from field_event_ood_balanced_v0 import scene_bal
from field_event_ood_v1 import EVENTS

D = 64
SEEDS = [31, 32, 33]


class RawFieldContact(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.patch_proj = nn.Linear(64, D)
        self.pos = nn.Parameter(torch.zeros(1, 30, D))
        self.action_proj = nn.Linear(5, D)
        self.attn = nn.Linear(D, 1)
        self.head = nn.Linear(D, 10)

    def forward(self, obs, action):
        x = self.conv(obs)
        x = x.flatten(2).transpose(1, 2)       # [B, 30, 64] continuous, no codebook
        x = F.relu(self.patch_proj(x)) + self.pos
        act = self.action_proj(action).unsqueeze(1)
        seq = torch.cat([x, act], dim=1)        # one field, action token
        w = torch.softmax(self.attn(seq), dim=1)
        z = (seq * w).sum(dim=1)
        return self.head(z)


def to_tensors(scenes):
    obs = torch.tensor(np.stack([np.asarray(o) for o, _, _ in scenes]),
                       dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    act = torch.tensor([a for _, a, _ in scenes], dtype=torch.long)
    y = torch.tensor([EVENTS.index(e) for _, _, e in scenes], dtype=torch.long)
    return obs, act, y


def main():
    tr_scenes, _ = make_data(120, 20265001)
    rng = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rng)
            te_scenes.append((o, a, actual))
    tr_obs, tr_act, tr_y = to_tensors(tr_scenes)
    te_obs, te_act, te_y = to_tensors(te_scenes)
    out = {"note": "raw-pixel field v2 (3 conv layers + position + action token) -> world event; 1200 train scenes x 60 epochs; "
                   "no k-means tokens / rule symbols / hand rules; toy; not L1/相元; no slow loop", "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = RawFieldContact()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(60):
            model.train()
            perm = torch.randperm(len(tr_y)) if False else np.random.default_rng(seed + epoch).permutation(len(tr_y))
            for i in range(0, len(tr_y), 16):
                idx = perm[i:i + 16]
                b_obs = tr_obs[idx]
                b_act = F.one_hot(tr_act[idx], 5).float()
                loss = F.cross_entropy(model(b_obs, b_act), tr_y[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            act = F.one_hot(te_act, 5).float()
            full = float((model(te_obs, act).argmax(-1) == te_y).float().mean())
            no_img = float((model(torch.zeros_like(te_obs), act).argmax(-1) == te_y).float().mean())
            no_act = float((model(te_obs, torch.zeros_like(act)).argmax(-1) == te_y).float().mean())
        out["seeds"][str(seed)] = {
            "full": full, "no_image": no_img, "no_action": no_act,
            "params": sum(p.numel() for p in model.parameters()),
        }
    for k in ("full", "no_image", "no_action"):
        out["mean_" + k] = float(np.mean([out["seeds"][str(s)][k] for s in SEEDS]))
    open(os.path.join(HERE, "raw_field_contact_v2_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
