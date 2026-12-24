# -*- coding: utf-8 -*-
"""Pre-registered v29: reload v28 20M+ checkpoints, zero fast/slow, train 200
more steps on real v12 K=32 4-pair recall; CPU; toy only."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE
from field_v8_train import DynamicGeneralReadModel
from field_general_read_train import field_from_arrays
from field_v12_train import load_pairs_k32, make_episode

SEEDS = [20262701, 20262702, 20262703]
AUDIO_OFF = OFFSET["audio"]; QUERY = 63


def main():
    torch.set_num_threads(4); t0 = time.time()
    pairs, audio_metrics = load_pairs_k32()
    res = {"prereg": "field_v29_preregistration.md", "seeds": SEEDS,
           "source": "v28 checkpoints, fast/slow zeroed, +200 steps; v12 K=32 4-pair",
           "d": 1600, "additional_steps": 200, "batch": 1, "eval_n": 200,
           "random_baseline": 1 / 32,
           "criterion": "read/write mean >= .80 and every seed >= .70; no NaN",
           "v28_1_preserved": "field_v28_1_results.json", "runs": [], "passed": False}
    eval_rng = np.random.default_rng(20262700)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed + 1)
        model = DynamicGeneralReadModel(d=1600)
        sd_path = os.path.join(HERE, "field_v28_seed%d.pt" % seed)
        model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
        # reset dynamic synapse buffers
        model.fast.zero_(); model.slow.zero_()
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(200):
            seq, mods, target, meta = make_episode(rng, pairs, 4)
            x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0); y = torch.tensor([target])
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
        ev = [make_episode(eval_rng, pairs, 4) for _ in range(200)]
        ro = wo = 0; confs = []
        with torch.no_grad():
            for seq, mods, target, meta in ev:
                rl, wl, _ = model(torch.tensor(seq).unsqueeze(0), torch.tensor(mods).unsqueeze(0))
                ro += int(int(rl[0].argmax()) == target)
                wo += int(int(wl[0].argmax()) == target)
                confs.append(float(F.softmax(wl, dim=-1).max()))
        row = {"seed": seed, "nan": nan,
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "read_acc": round(ro / 200, 4), "write_acc": round(wo / 200, 4),
               "conf": round(float(np.mean(confs)), 5),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "field_v29_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    model = DynamicGeneralReadModel(d=1600)
    sd_path = os.path.join(HERE, "field_v29_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20262710); done = next_ok = 0; saved = False
    for _ in range(40):
        seq, mods, target, meta = make_episode(wb_rng, pairs, 4)
        with torch.no_grad():
            rl, wl, _ = model(torch.tensor(seq).unsqueeze(0), torch.tensor(mods).unsqueeze(0))
            wp = int(wl[0].argmax()); conf = float(F.softmax(wl, dim=-1).max())
        if conf < 0.90: continue
        fld = field_from_arrays(seq, mods)
        fld.append("audio", "writeback", wp % STRIDE)
        ps = meta["pairs"]; qi = meta["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY); fld.append("video", "query_key", ps[ni]["video_code"])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl2, wl2, _ = model(tok, mod)
            next_pred = int(rl2[0].argmax())
        next_ok += int(next_pred == (AUDIO_OFF + ps[ni]["audio_code"])); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_v29_field.json")); saved = True
    model2 = DynamicGeneralReadModel(d=1600); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v29_field.json"}
    res["reload_exact"] = reload_exact
    res["mean_read"] = round(float(np.mean([r["read_acc"] for r in res["runs"]])), 4)
    res["mean_write"] = round(float(np.mean([r["write_acc"] for r in res["runs"]])), 4)
    res["params"] = sum(p.numel() for p in model.parameters())
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(res["mean_read"] >= .80 and min(r["read_acc"] for r in res["runs"]) >= .70 and
                         res["mean_write"] >= .80 and min(r["write_acc"] for r in res["runs"]) >= .70 and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v29 v28 20M+ checkpoints with fast/slow zeroed, 200 more steps; real video/audio 4-pair toy; "
                   "not full T2-T5/capability; no release.")
    open(os.path.join(HERE, "field_v29_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
