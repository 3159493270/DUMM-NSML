# -*- coding: utf-8 -*-
"""Shared-field smoke for L1 color/position sandboxes (no training yet).
One small CNN/patch encoder -> one field token sequence -> one policy head,
shared by BOTH environments. Raw RGB observations only; labels only in info."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sandbox_l1_envs import ColorSandboxEnv, PositionSandboxEnv

D = 48


class SharedFieldAgent(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.d = d
        self.patch = nn.Linear(8 * 8 * 3, d)
        self.pos = nn.Parameter(torch.randn(30, d) * 0.02)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.policy = nn.Linear(d, 5)
        self.value = nn.Linear(d, 1)

    def tokens(self, obs):
        # obs [B, 48, 40, 3] float 0..1; 6x5 patches of 8x8 = 30 tokens
        b = obs.shape[0]
        x = obs.unfold(1, 8, 8).unfold(2, 8, 8)  # B,6,5,3,8,8
        x = x.permute(0, 1, 2, 4, 5, 3).reshape(b, 30, 192)
        return self.gru(self.patch(x) + self.pos)[0]

    def forward(self, obs, state=None):
        h = self.tokens(obs)
        last = h[:, -1]
        return self.policy(last), self.value(last), h, last


def smoke():
    torch.manual_seed(20260704)
    agent = SharedFieldAgent()
    rng = np.random.default_rng(20260704)
    out = {"note": "shared-field forward smoke only; no training; no labels in obs",
           "model": "SharedFieldAgent d=48; 30 patch tokens; one policy head",
           "envs": {}}
    for name, env, mask in [("color", ColorSandboxEnv(seed=20260704), None),
                            ("position", PositionSandboxEnv(seed=20260704), [0, 1, 2, 3])]:
        rows = []
        for ep in range(10):
            obs, info = env.reset(); done = False; steps = 0; rsum = 0.0
            while not done and steps < 40:
                x = torch.tensor(obs, dtype=torch.float32)[None] / 255.0
                with torch.no_grad():
                    logits, val, field, last = agent(x)
                if mask is not None:
                    logits = logits[:, mask]
                    a = int(mask[int(logits.argmax(-1).item())])
                else:
                    a = int(logits.argmax(-1).item())
                obs, r, done, info = env.step(a)
                rsum += r; steps += 1
            rows.append({"steps": steps, "reward": round(rsum, 4),
                         "field_shape": list(field.shape), "policy_shape": list(logits.shape),
                         "action_dim": 5 if mask is None else len(mask)})
        out["envs"][name] = {"rows": rows,
                             "field_shape": rows[0]["field_shape"],
                             "policy_shape": rows[0]["policy_shape"] if rows else None}
    open(os.path.join(HERE, "sandbox_shared_field_smoke.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                      for k, v in out["envs"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    smoke()
