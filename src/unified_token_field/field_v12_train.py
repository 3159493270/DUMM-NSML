# -*- coding: utf-8 -*-
"""Pre-registered v12: real preview video/audio, K=32 k-means codebooks, train
N=8, eval N=4/8/16/32. General masked read + fast/slow; toy only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import OFFSET, STRIDE, MODALITIES, MODALITY_IDS
from field_v8_train import DynamicGeneralReadModel
from field_general_read_train import field_from_arrays
from field_real_av_train import (VIDEO_PATH, VIDEO_OFF, AUDIO_OFF, VIDEO_MID, AUDIO_MID,
                                 QUERY, load_audio_11k)
from native_vq_tokenizer import KMeansCodebook, image_patches, audio_frames
import native_vq_real_video_demo as rv

SEEDS = [20261901, 20261902, 20261903]


def load_pairs_k32():
    # video codebook: K=32 on first 40 real frames
    vframes = rv.load_frames(VIDEO_PATH, 40, 64)
    vpatches = np.concatenate([image_patches(x) for x in vframes], 0)
    vcb = KMeansCodebook(k=32, seed=11).fit(vpatches)
    # audio codebook: K=32 on first 80% real preview audio frames
    audio = load_audio_11k(VIDEO_PATH)
    af = audio_frames(audio, frame_len=110)
    split = int(len(af) * 0.8)
    acb = KMeansCodebook(k=32, seed=12).fit(af[:split])
    acodes = acb.encode(af).astype(np.int64)
    audio_metrics = {"train_frames": split, "holdout_frames": len(af) - split,
                     "train_mse": round(acb.mse(af[:split]), 6),
                     "holdout_mse": round(acb.mse(af[split:]), 6)}
    frames = rv.load_frames(VIDEO_PATH, 1200, 64)
    pairs = []
    for i, fr in enumerate(frames):
        t = i / 24.0; ai = int(t * 100)
        if ai >= len(acodes): break
        patches = image_patches(fr); j = (i * 37) % len(patches)
        vc = int(vcb.encode(patches[j][None, :])[0])
        pairs.append({"frame": i, "time": t, "video_code": vc,
                      "audio_code": int(acodes[ai]), "patch_idx": j})
    np.savez_compressed(os.path.join(HERE, "field_v12_video_codebook.npz"), video_codebook=vcb.codebook)
    np.savez_compressed(os.path.join(HERE, "field_v12_audio_codebook.npz"), audio_codebook=acb.codebook)
    return pairs, audio_metrics


def make_episode(rng, pairs, n):
    by_v = {}
    for p in pairs:
        by_v.setdefault(p["video_code"], []).append(p)
    vcs = list(by_v.keys())
    if len(vcs) < n: raise RuntimeError("not enough distinct video codes: %d < %d" % (len(vcs), n))
    chosen_v = rng.choice(vcs, n, replace=False).tolist()
    chosen = [by_v[v][int(rng.integers(0, len(by_v[v])))] for v in chosen_v]
    qi = int(rng.integers(0, n)); seq, mods = [], []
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
    pairs, audio_metrics = load_pairs_k32()
    distinct = len(set(p["video_code"] for p in pairs))
    res = {"prereg": "field_v12_preregistration.md", "seeds": SEEDS,
           "source": VIDEO_PATH, "distinct_video_codes": distinct,
           "audio_codebook_k32": audio_metrics, "train_n_pairs": 8,
           "eval_n_pairs": [4, 8, 16, 32], "steps": 800, "batch": 16, "eval_n": 200,
           "random_baseline": 1 / 32,
           "criterion": "N=8 read/write mean>=.80 and each>=.70; N=4/16/32 mean>=.60; no NaN",
           "v11_preserved": "field_v11_results.json", "runs": [], "passed": False}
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
        for n in (4, 8, 16, 32):
            erng = np.random.default_rng(20261910 + n)
            ev = [eval_episode(model, erng, pairs, n) for _ in range(200)]
            row["read_acc_n%d" % n] = round(sum(e["read_ok"] for e in ev) / 200, 4)
            row["write_acc_n%d" % n] = round(sum(e["write_ok"] for e in ev) / 200, 4)
            row["conf_n%d" % n] = round(float(np.mean([e["write_conf"] for e in ev])), 5)
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_v12_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback N=8 / reload on seed1
    model = DynamicGeneralReadModel(d=48)
    sd_path = os.path.join(HERE, "field_v12_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261920); done = next_ok = 0; saved = False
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
            fld.save(os.path.join(HERE, "field_v12_field.json")); saved = True
    model2 = DynamicGeneralReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"n_pairs": 8, "episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v12_field.json"}
    res["reload_exact"] = reload_exact
    for n in (4, 8, 16, 32):
        res["mean_read_n%d" % n] = round(float(np.mean([r["read_acc_n%d" % n] for r in res["runs"]])), 4)
        res["mean_write_n%d" % n] = round(float(np.mean([r["write_acc_n%d" % n] for r in res["runs"]])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(distinct >= 8 and
                         res["mean_read_n8"] >= .80 and min(r["read_acc_n8"] for r in res["runs"]) >= .70 and
                         res["mean_write_n8"] >= .80 and min(r["write_acc_n8"] for r in res["runs"]) >= .70 and
                         res["mean_read_n4"] >= .60 and res["mean_read_n16"] >= .60 and res["mean_read_n32"] >= .60 and
                         res["mean_write_n4"] >= .60 and res["mean_write_n16"] >= .60 and res["mean_write_n32"] >= .60 and
                         finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v12 real video/audio K=32 codebooks; train N=8, eval N=4/8/16/32; general masked read + fast/slow; "
                   "toy only; not full T2/T3/T4/T5/architecture/capability/vehicle; no release.")
    open(os.path.join(HERE, "field_v12_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
