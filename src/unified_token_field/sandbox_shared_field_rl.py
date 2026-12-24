# -*- coding: utf-8 -*-
"""Shared-field REINFORCE smoke on color/position L1 sandboxes.
No labels in training: only raw obs, action, reward, done. info["success"]
is read only during evaluation. See sandbox_shared_field_rl_prereg.md."""
import argparse, json, os, sys, time
import numpy as np
import torch
from torch.distributions import Categorical

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sandbox_shared_field import SharedFieldAgent
from sandbox_l1_envs import ColorSandboxEnv, PositionSandboxEnv

MASK = {"color": None, "position": [0, 1, 2, 3]}
GAMMA = 0.99
ENTROPY = 0.01
LR = 1e-3
MAX_STEPS = 40


def tensor_obs(obs):
    return torch.tensor(obs, dtype=torch.float32)[None] / 255.0


def collect(agent, env, mask, gamma=GAMMA):
    obs, _ = env.reset()
    logps, vals, ents, rews = [], [], [], []
    for t in range(MAX_STEPS):
        logits, val, _, _ = agent(tensor_obs(obs))
        if mask is not None:
            logits = logits[:, mask]
        dist = Categorical(logits=logits)
        idx = dist.sample()
        ai = int(idx.item())
        action = mask[ai] if mask is not None else ai
        logps.append(dist.log_prob(idx).squeeze())
        vals.append(val.squeeze())
        ents.append(dist.entropy().mean())
        obs, r, done, _ = env.step(action)
        rews.append(float(r))
        if done:
            break
    returns = []
    R = 0.0
    for r in reversed(rews):
        R = r + gamma * R
        returns.insert(0, R)
    returns = torch.tensor(returns, dtype=torch.float32)
    logps = torch.stack(logps)
    vals = torch.stack(vals)
    adv = returns - vals.detach()
    loss = (-(logps * adv).mean() - ENTROPY * torch.stack(ents).mean()
            + 0.5 * ((vals - returns) ** 2).mean())
    return loss, float(sum(rews)), len(rews)


def evaluate(agent, env, mask, episodes=20):
    agent.eval()
    succ = 0; total_r = 0.0; steps_total = 0
    with torch.no_grad():
        for ep in range(episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                logits, _, _, _ = agent(tensor_obs(obs))
                if mask is not None:
                    logits = logits[:, mask]
                    ai = int(logits.argmax(-1).item())
                    action = mask[ai]
                else:
                    action = int(logits.argmax(-1).item())
                obs, r, done, info = env.step(action)
                total_r += float(r); steps_total += 1
            succ += int(info.get("success", False))
    agent.train()
    return {"success": succ, "episodes": episodes,
            "success_rate": round(succ / episodes, 3),
            "mean_reward": round(total_r / episodes, 4),
            "mean_steps": round(steps_total / episodes, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260705)
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    agent = SharedFieldAgent()
    opt = torch.optim.Adam(agent.parameters(), lr=LR)
    train = {"color": ColorSandboxEnv(seed=args.seed + 1),
             "position": PositionSandboxEnv(seed=args.seed + 2)}
    ev = {"color": ColorSandboxEnv(seed=args.seed + 3),
          "position": PositionSandboxEnv(seed=args.seed + 4)}
    out = {"prereg": "sandbox_shared_field_rl_prereg.md",
           "config": {"episodes_per_env": args.episodes, "eval_every": args.eval_every,
                      "seed": args.seed, "lr": LR, "gamma": GAMMA, "entropy": ENTROPY,
                      "max_steps": MAX_STEPS, "model": "SharedFieldAgent d=48"},
           "note": "REINFORCE shared-field smoke; rewards only; no labels; not L1/paper",
           "evals": []}

    def do_eval(tag):
        row = {"train_episodes_per_env": tag, "elapsed_s": round(time.time() - t0, 1)}
        for name in ("color", "position"):
            row[name] = evaluate(agent, ev[name], MASK[name])
        out["evals"].append(row)
        print("EVAL", json.dumps(row, ensure_ascii=False), flush=True)

    do_eval(0)
    train_returns = {"color": [], "position": []}
    for ep in range(args.episodes):
        for name in ("color", "position"):
            loss, ret, n = collect(agent, train[name], MASK[name])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            train_returns[name].append(ret)
        if (ep + 1) % args.eval_every == 0:
            do_eval(ep + 1)
            for name in train_returns:
                tail = train_returns[name][-args.eval_every:]
                out.setdefault("train_tail", {}).setdefault(name, []).append(
                    {"ep": ep + 1, "mean_return": round(float(np.mean(tail)), 4)})

    out["final"] = out["evals"][-1]
    out["train_return_last50"] = {k: round(float(np.mean(v[-50:])), 4)
                                  for k, v in train_returns.items()}
    out["elapsed_s"] = round(time.time() - t0, 1)
    open(os.path.join(HERE, "sandbox_shared_field_rl_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print("DONE", json.dumps({k: out[k] for k in ("final", "train_return_last50", "elapsed_s")},
                             ensure_ascii=False))


if __name__ == "__main__":
    main()
