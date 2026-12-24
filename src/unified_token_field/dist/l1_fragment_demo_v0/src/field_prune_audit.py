# -*- coding: utf-8 -*-
"""Pre-registered v3.2: slow replay + dynamic-synapse element pruning audit on
v3.1 checkpoints. Toy only; no release."""
import hashlib, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import field_dynamic_readwrite_v31_train as v31
import field_dynamic_readwrite_train as v3

SEEDS = [20261271, 20261272, 20261273]
FRACS = [0.10, 0.30, 0.50]


def base_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        if k in ("fast", "slow"): continue
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def prune(mat, frac):
    flat = mat.flatten()
    k = int(flat.numel() * frac)
    if k <= 0: return 0
    idx = torch.topk(flat.abs(), k, largest=False).indices
    flat[idx] = 0.0
    return k


def evaluate(model, rng, n=200):
    ev = [v3.eval_episode(model, rng) for _ in range(n)]
    return (sum(e["read_ok"] for e in ev) / n, sum(e["write_ok"] for e in ev) / n,
            float(np.mean([e["write_conf"] for e in ev])))


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_prune_audit_preregistration.md", "seeds": SEEDS,
           "prune_fracs": FRACS, "eval_n": 200, "replay_batch": 32, "replay_steps": 100,
           "criterion": "after prune+slow replay read/write >= .80 for all seeds/fracs; no NaN; base params unchanged",
           "v3_negative_preserved": "field_dynamic_readwrite_results.json",
           "v31_preserved": "field_dynamic_readwrite_v31_results.json", "runs": []}
    t0 = time.time()
    # fixed replay buffer + fixed eval streams
    replay_rng = np.random.default_rng(20261310); rx, rm, _ = v3.make_batch(replay_rng, 32)
    for seed in SEEDS:
        path = os.path.join(HERE, "field_dynamic_readwrite_v31_seed%d.pt" % seed)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        base_model = v31.StableDynamicModel(d=48); base_model.load_state_dict(sd); base_model.eval()
        eval_rng = np.random.default_rng(20261290)
        br, bw, _ = evaluate(base_model, eval_rng); bh = base_hash(base_model)
        for frac in FRACS:
            model = v31.StableDynamicModel(d=48); model.load_state_dict(sd); model.eval()
            fast0 = float(model.fast.norm()); slow0 = float(model.slow.norm())
            pf = prune(model.fast, frac); ps = prune(model.slow, frac)
            eval_rng2 = np.random.default_rng(20261290)
            pr, pw, _ = evaluate(model, eval_rng2)
            fast_snap = model.fast.detach().clone()
            slow_snap = model.slow.detach().clone()
            for _ in range(100):
                model.slow_replay(rx, rm, replay_lr=.005)
            fast_unchanged = bool(torch.equal(fast_snap, model.fast))
            slow_changed = not bool(torch.equal(slow_snap, model.slow))
            delta_slow = float((model.slow - slow_snap).abs().max())
            eval_rng3 = np.random.default_rng(20261290)
            rr, rw, conf = evaluate(model, eval_rng3)
            # exact reload of pruned+replayed fast/slow
            tmp = os.path.join(HERE, "_tmp_prune_state.pt")
            torch.save(model.state_dict(), tmp)
            m2 = v31.StableDynamicModel(d=48); m2.load_state_dict(torch.load(tmp, map_location="cpu", weights_only=True))
            reload_exact = bool(torch.equal(model.fast, m2.fast) and torch.equal(model.slow, m2.slow))
            os.remove(tmp)
            row = {"seed": seed, "frac": frac, "pruned_fast": pf, "pruned_slow": ps,
                   "base_read": round(br, 4), "base_write": round(bw, 4),
                   "pruned_read": round(pr, 4), "pruned_write": round(pw, 4),
                   "replay_read": round(rr, 4), "replay_write": round(rw, 4),
                   "replay_conf_mean": round(conf, 5),
                   "fast_norm_before": round(fast0, 6), "fast_norm_after": round(float(model.fast.norm()), 6),
                   "slow_norm_before": round(slow0, 6), "slow_norm_after": round(float(model.slow.norm()), 6),
                   "delta_slow_max": round(delta_slow, 6),
                   "fast_unchanged_by_slow": fast_unchanged, "slow_changed_by_replay": slow_changed,
                   "base_hash_unchanged": bool(base_hash(model) == bh), "reload_exact": reload_exact}
            res["runs"].append(row)
            print("RUN", row, flush=True)
    runs = res["runs"]
    res["passed"] = bool(all(r["replay_read"] >= .80 and r["replay_write"] >= .80 and
                             r["fast_unchanged_by_slow"] and r["base_hash_unchanged"] and r["reload_exact"]
                             for r in runs))
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("Element pruning of fast/slow 10/30/50% + 100 slow replay steps on fixed 32-episode buffer; "
                   "base params unchanged; toy only; not structural pruning, not full T4/ΔW audit, no release.")
    open(os.path.join(HERE, "field_prune_audit_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
