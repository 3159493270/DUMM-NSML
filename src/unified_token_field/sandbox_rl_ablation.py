# -*- coding: utf-8 -*-
"""Fixed-protocol ablation: shared vs single-env vs random baseline.
See sandbox_rl_ablation_prereg.md. Training uses only obs/action/reward/done;
info['success'] is read only in evaluation."""
import json, os, sys, time
from collections import Counter
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sandbox_shared_field import SharedFieldAgent
from sandbox_shared_field_rl import collect, tensor_obs, MASK
from sandbox_l1_envs import ColorSandboxEnv, PositionSandboxEnv

SEED = 20260705
EPISODES = 300
EVAL_COLOR_SEED = 20260707
EVAL_POS_SEED = 20260708


def train(mode, seed=SEED, episodes=EPISODES):
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = SharedFieldAgent()
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    envs = {}
    if mode in ("shared", "color_only"):
        envs["color"] = ColorSandboxEnv(seed=seed + 1)
    if mode in ("shared", "position_only"):
        envs["position"] = PositionSandboxEnv(seed=seed + 2)
    names = ["color", "position"] if mode == "shared" else list(envs.keys())
    returns = {n: [] for n in names}
    for ep in range(episodes):
        for name in names:
            loss, ret, n = collect(agent, envs[name], MASK[name])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            returns[name].append(ret)
    tail = {n: round(float(np.mean(returns[n][-50:])), 4) for n in names}
    return agent, tail


def eval_full(agent, env_cls, env_seed, kind, episodes=20, random_policy=False, rng=None):
    env = env_cls(seed=env_seed)
    actions = Counter(); success = 0; total_r = 0.0; total_steps = 0
    if agent is not None:
        agent.eval()
    for _ in range(episodes):
        obs, _ = env.reset(); done = False
        while not done:
            if random_policy:
                a = int(rng.integers(5 if kind == "color" else 4))
            else:
                with torch.no_grad():
                    logits, _, _, _ = agent(tensor_obs(obs))
                if kind == "position":
                    logits = logits[:, :4]
                a = int(logits.argmax(-1).item())
            obs, r, done, info = env.step(a)
            actions[a] += 1; total_r += float(r); total_steps += 1
        success += int(info.get("success", False))
    if agent is not None:
        agent.train()
    return {"success": success, "episodes": episodes,
            "success_rate": round(success / episodes, 3),
            "mean_reward": round(total_r / episodes, 4),
            "mean_steps": round(total_steps / episodes, 2),
            "action_counts": {str(k): int(v) for k, v in sorted(actions.items())}}


def main():
    t0 = time.time()
    out = {"prereg": "sandbox_rl_ablation_prereg.md",
           "config": {"seed": SEED, "episodes": EPISODES,
                      "eval_color_seed": EVAL_COLOR_SEED,
                      "eval_pos_seed": EVAL_POS_SEED},
           "note": "fixed-protocol ablation; no labels in training; not L1/paper",
           "arms": {}}
    rng = np.random.default_rng(SEED + 10)
    out["arms"]["random"] = {
        "color": eval_full(None, ColorSandboxEnv, EVAL_COLOR_SEED, "color",
                           random_policy=True, rng=rng),
        "position": eval_full(None, PositionSandboxEnv, EVAL_POS_SEED, "position",
                              random_policy=True, rng=rng)}
    print("random", json.dumps(out["arms"]["random"], ensure_ascii=False), flush=True)

    for mode in ("shared", "color_only", "position_only"):
        agent, tail = train(mode)
        torch.save(agent.state_dict(), os.path.join(HERE, f"sandbox_rl_{mode}.pt"))
        arm = {"train_return_last50": tail,
               "color": eval_full(agent, ColorSandboxEnv, EVAL_COLOR_SEED, "color"),
               "position": eval_full(agent, PositionSandboxEnv, EVAL_POS_SEED, "position")}
        out["arms"][mode] = arm
        print(mode, json.dumps(arm, ensure_ascii=False), flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    open(os.path.join(HERE, "sandbox_rl_ablation_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print("DONE", out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
