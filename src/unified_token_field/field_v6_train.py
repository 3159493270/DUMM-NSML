# -*- coding: utf-8 -*-
"""Pre-registered v6: full toy loop (multimodal keys -> audio values + read/write
heads + fast/slow + same-field writeback + state_dict). Toy only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import field_dynamic_readwrite_v31_train as v31
import field_multimodal_v5_train as v5

SEEDS = [20261311, 20261312, 20261313]
AUD = v5.AUD; QUERY = v5.QUERY


def make_batch(rng, n=32):
    return v5.make_batch(rng, n)


def eval_episode(model, rng):
    return v5.eval_episode(model, rng)


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_v6_preregistration.md", "seeds": SEEDS, "steps": 800,
           "batch": 32, "eval_n": 200, "random_baseline": 1 / 16,
           "criterion": "read/write mean >= .80 and every seed >= .70; finite",
           "task": "image/graphic/video key tokens -> audio value tokens; read+write heads; fast/slow; writeback; state_dict",
           "v5_preserved": "field_multimodal_v5_results.json",
           "v31_preserved": "field_dynamic_readwrite_v31_results.json", "runs": []}
    t0 = time.time(); eval_rng = np.random.default_rng(20261300)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = v31.StableDynamicModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan_seen = False
        for step in range(800):
            x, m, y = make_batch(rng, 32)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            if not torch.isfinite(loss):
                nan_seen = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.fast_update(x, m, decay=.99, lr=.005)
            if step % 100 == 99:
                model.slow_replay(x, m, replay_lr=.005)
            losses.append(float(loss.item()))
        if not nan_seen:
            model.slow_replay(x, m, replay_lr=.005)
        model.eval()
        ev = [eval_episode(model, eval_rng) for _ in range(200)]
        read_acc = sum(e["read_ok"] for e in ev) / 200 if ev else 0.0
        write_acc = sum(e["write_ok"] for e in ev) / 200 if ev else 0.0
        conf = float(np.mean([e["write_conf"] for e in ev])) if ev else float("nan")
        row = {"seed": seed, "read_acc": round(read_acc, 4), "write_acc": round(write_acc, 4),
               "write_conf_mean": round(conf, 5) if conf == conf else None,
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "nan_seen": nan_seen, "params": sum(p.numel() for p in model.parameters()),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_v6_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    # writeback / next-turn on seed1
    model = v31.StableDynamicModel(d=48)
    sd_path = os.path.join(HERE, "field_v6_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261310); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng)
        if e["write_conf"] < 0.90: continue
        fld = v5.field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(v5.MODALITIES[tid // v5.STRIDE], "writeback", tid % v5.STRIDE)
        keys = e["meta"]["keys"]; vs = e["meta"]["vals"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY)
        k = keys[ni]; fld.append(k[0], "query_key", k[2])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == AUD + vs[ni]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_v6_field.json")); saved = True
    model2 = v31.StableDynamicModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v6_field.json"}
    res["reload_exact"] = reload_exact
    read = [r["read_acc"] for r in res["runs"]]; write = [r["write_acc"] for r in res["runs"]]
    finite = all(not r["nan_seen"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["mean_read_acc"] = round(float(np.mean(read)), 4); res["mean_write_acc"] = round(float(np.mean(write)), 4)
    res["passed"] = bool(np.mean(read) >= .80 and min(read) >= .70 and np.mean(write) >= .80 and min(write) >= .70
                         and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v6 full toy loop: unified flat field + image/graphic/video->audio tokens + attention read + write head + "
                   "fast/slow normalized + same-field writeback + state_dict; synthetic codebooks/commands; toy only; "
                   "not full T2/T3/T4/T5/architecture/real data/capability/vehicle; no release.")
    open(os.path.join(HERE, "field_v6_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
