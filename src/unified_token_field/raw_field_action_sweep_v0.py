# -*- coding: utf-8 -*-
"""Raw-field action-sweep: same raw observation, all 5 actions -> different
world events; action must participate. No token vocabulary / rule symbols /
hand rules. Toy; not L1/相元; no slow loop."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_rule_field_v0 import RealRuleFieldV0
from field_event_ood_v1 import EVENTS

D = 64
SEEDS = [31, 32, 33]


def scene_env(ev, rng):
    env = RealRuleFieldV0(seed=1)
    base = ev.replace("+fall", "")
    is_fall = ev.endswith("+fall")
    if base == "moved":
        c = int(rng.integers(0, 5)); agent, facing = (4, c), 0; blocks = []; a = 0
        excluded = {c}
    elif base == "blocked":
        c = int(rng.integers(0, 3)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "light"}, {"pos": (4, c + 2), "weight": "heavy"}]
        a = 4; excluded = {c, c + 1, c + 2}
    elif base == "blocked_heavy":
        c = int(rng.integers(0, 4)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "heavy"}]; a = 4; excluded = {c, c + 1}
    elif base == "pushed":
        c = int(rng.integers(0, 3)); agent, facing = (4, c), 3
        blocks = [{"pos": (4, c + 1), "weight": "light"}]; a = 4; excluded = {c, c + 1, c + 2}
    elif base == "no_block":
        c = int(rng.integers(0, 5)); agent = (4, c); facing = 3 if c < 4 else 2
        front = c + 1 if c < 4 else c - 1
        blocks = []; a = 4; excluded = {c, front}
    else:
        raise ValueError(ev)
    air = [{"pos": (0, int(rng.integers(0, 5))), "weight": "light"}] if is_fall else []
    free = [col for col in range(5) if col not in excluded]
    rng.shuffle(free)
    n_extra = int(rng.integers(0, 3))
    extras = [{"pos": (4, col), "weight": "light" if rng.random() < 0.5 else "heavy"}
              for col in free[:min(n_extra, len(free))]]
    env.set_state(agent=agent, facing=facing, blocks=blocks + air + extras)
    return env


def sweep(ev, rng, n_scenes):
    rows = []
    for _ in range(n_scenes):
        env = scene_env(ev, rng)
        obs = env.obs()
        st = env.info()
        for a in range(5):
            e = RealRuleFieldV0(seed=1)
            e.set_state(st["agent"], st["facing"], st["blocks"])
            _, _, _, info = e.step(a)
            rows.append((obs, a, info["event"]))
    return rows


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
        x = x.flatten(2).transpose(1, 2)
        x = F.relu(self.patch_proj(x)) + self.pos
        act = self.action_proj(action).unsqueeze(1)
        seq = torch.cat([x, act], dim=1)
        w = torch.softmax(self.attn(seq), dim=1)
        z = (seq * w).sum(dim=1)
        return self.head(z)


def to_tensors(rows):
    obs = torch.tensor(np.stack([r[0] for r in rows]), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    act = torch.tensor([r[1] for r in rows], dtype=torch.long)
    y = torch.tensor([EVENTS.index(r[2]) for r in rows], dtype=torch.long)
    return obs, act, y


def main():
    rng = np.random.default_rng(20269000)
    tr_rows = []; te_rows = []
    for ev in EVENTS:
        tr_rows += sweep(ev, rng, 12)
        te_rows += sweep(ev, rng, 24)
    tr_obs, tr_act, tr_y = to_tensors(tr_rows)
    te_obs, te_act, te_y = to_tensors(te_rows)
    out = {"note": "raw-field action-sweep; same scene x 5 actions; no vocab/rules; toy; not L1/相元",
           "n_train": len(tr_rows), "n_test": len(te_rows), "seeds": {}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = RawFieldContact()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(50):
            model.train()
            perm = np.random.default_rng(seed + epoch).permutation(len(tr_y))
            for i in range(0, len(tr_y), 32):
                idx = perm[i:i + 32]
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
        out["seeds"][str(seed)] = {"full": full, "no_image": no_img, "no_action": no_act,
                                   "params": sum(p.numel() for p in model.parameters())}
    for k in ("full", "no_image", "no_action"):
        out["mean_" + k] = float(np.mean([out["seeds"][str(s)][k] for s in SEEDS]))
    open(os.path.join(HERE, "raw_field_action_sweep_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
