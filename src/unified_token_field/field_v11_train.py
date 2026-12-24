# -*- coding: utf-8 -*-
"""Pre-registered v11: real video/audio memory capacity: train N=8, eval N=4/8/16.
General masked read + fast/slow; toy only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import OFFSET, STRIDE, MODALITIES, MODALITY_IDS
from field_v8_train import DynamicGeneralReadModel
from field_general_read_train import field_from_arrays
from field_real_av_v91_train import load_pairs_v91, AUDIO_OFF, QUERY
from field_real_av_train import VIDEO_MID, AUDIO_MID, VIDEO_OFF

SEEDS = [20261801, 20261802, 20261803]


def make_episode(rng, pairs, n):
    by_v = {}
    for p in pairs:
        by_v.setdefault(p["video_code"], []).append(p)
    vcs = list(by_v.keys())
    if len(vcs) < n: raise RuntimeError("not enough video codes")
    chosen_v = rng.choice(vcs, n, replace=False).tolist()
    chosen = [by_v[v][int(rng.integers(0, len(by_v[v])))] for v in chosen_v]
    qi = int(rng.integers(0, n))
    seq, mods = [], []
    for p in chosen:
        seq += [VIDEO_OFF + p["video_code"], AUDIO_OFF + p["audio_code"]]
        mods += [VIDEO_MID, AUDIO_MID]
    seq.append(QUERY); mods.append(MODALITY_IDS["text"])
    seq.append(VIDEO_OFF + chosen[qi]["video_code"]); mods.append(VIDEO_MID)
    return seq, mods, AUDIO_OFF + chosen[qi]["audio_code"], {"pairs": chosen, "qi": qi}


def make_batch(rng, pairs, n_pairs, n=16):
    rows = [make_episode(rng, pairs, n_pairs) for _ in range(n)]
    return (torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
            torch.tensor([r[2] for r in rows]))


def eval_episode(model, rng, pairs, n_pairs):
    seq, mods, target, meta = make_episode(rng, pairs, n_pairs)
    x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
    with torch.no_grad():
        rl, wl, attn = model(x, m)
        r = int(rl.argmax(-1).item()); w = int(wl.argmax(-1).item())
        conf = float(F.softmax(wl, dim=-1).max())
    return {"seq": seq, "mods": mods, "target": target, "meta": meta,
            "read_pred": r, "write_pred": w, "write_conf": conf,
            "read_ok": bool(r == target), "write_ok": bool(w == target)}


def main():
    torch.set_num_threads(4); t0 = time.time()
    pairs, audio_metrics, n_aframes = load_pairs_v91()
    res = {"prereg": "field_v11_preregistration.md", "seeds": SEEDS,
           "source": "v9.1 real video/audio pairs", "distinct_video_codes": len(set(p["video_code"] for p in pairs)),
           "train_n_pairs": 8, "eval_n_pairs": [4, 8, 16], "steps": 800, "batch": 16,
           "eval_n": 200, "random_baseline": 1 / 16,
           "criterion": "N=8 read/write mean>=.80 and each>=.70; N=4/16 mean>=.60; no NaN",
           "v10_preserved": "field_v10_results.json", "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = DynamicGeneralReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(800):
            x, m, y = make_batch(rng, pairs, 8, 16)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            if not torch.isfinite(loss): nan = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.fast_update(x, m, decay=.99, lr=.005)
            if step % 100 == 99: model.slow_replay(x, m, replay_lr=.005)
            losses.append(float(loss.item()))
        if not nan: model.slow_replay(x, m, replay_lr=.005)
        model.eval()
        row = {"seed": seed, "nan": nan, "params": sum(p.numel() for p in model.parameters()),
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        for n in (4, 8, 16):
            erng = np.random.default_rng(20261810 + n)
            ev = [eval_episode(model, erng, pairs, n) for _ in range(200)]
            row["read_acc_n%d" % n] = round(sum(e["read_ok"] for e in ev) / 200, 4)
            row["write_acc_n%d" % n] = round(sum(e["write_ok"] for e in ev) / 200, 4)
            row["conf_n%d" % n] = round(float(np.mean([e["write_conf"] for e in ev])), 5)
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_v11_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback N=8 / reload on seed1
    model = DynamicGeneralReadModel(d=48)
    sd_path = os.path.join(HERE, "field_v11_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261820); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng, pairs, 8)
        if e["write_conf"] < 0.90: continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ps = e["meta"]["pairs"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 8
        fld.append("text", "byte", QUERY)
        fld.append("video", "query_key", ps[ni]["video_code"])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == AUDIO_OFF + ps[ni]["audio_code"]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_v11_field.json")); saved = True
    model2 = DynamicGeneralReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"n_pairs": 8, "episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v11_field.json"}
    res["reload_exact"] = reload_exact
    for n in (4, 8, 16):
        res["mean_read_n%d" % n] = round(float(np.mean([r["read_acc_n%d" % n] for r in res["runs"]])), 4)
        res["mean_write_n%d" % n] = round(float(np.mean([r["write_acc_n%d" % n] for r in res["runs"]])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(res["mean_read_n8"] >= .80 and min(r["read_acc_n8"] for r in res["runs"]) >= .70 and
                         res["mean_write_n8"] >= .80 and min(r["write_acc_n8"] for r in res["runs"]) >= .70 and
                         res["mean_read_n4"] >= .60 and res["mean_read_n16"] >= .60 and
                         res["mean_write_n4"] >= .60 and res["mean_write_n16"] >= .60 and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v11 real video/audio capacity: train N=8, eval N=4/8/16; general masked read + fast/slow; "
                   "toy only; not full T2/T3/T4/T5/architecture/capability/vehicle; no release.")
    open(os.path.join(HERE, "field_v11_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
