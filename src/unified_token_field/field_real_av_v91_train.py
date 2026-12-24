# -*- coding: utf-8 -*-
"""v9.1: real preview video frame patch code (sampled patch, more distinct keys)
-> real same-time audio code; audio codebook trained on the preview's own audio.
v9 preserved; toy only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE
from field_v8_train import DynamicGeneralReadModel
from field_general_read_train import field_from_arrays
from field_real_av_train import (VIDEO_PATH, make_episode, make_batch, eval_episode,
                                 load_audio_11k)
from native_vq_tokenizer import KMeansCodebook, image_patches, audio_frames
import native_vq_real_video_demo as rv

SEEDS = [20261711, 20261712, 20261713]
AUDIO_OFF = OFFSET["audio"]; QUERY = 63


def load_pairs_v91():
    frames = rv.load_frames(VIDEO_PATH, 1200, 64)
    audio = load_audio_11k(VIDEO_PATH)
    af = audio_frames(audio, frame_len=110)
    split = int(len(af) * 0.8)
    acb = KMeansCodebook(k=16, seed=7).fit(af[:split])
    acodes = acb.encode(af).astype(np.int64)
    audio_metrics = {"train_frames": split, "holdout_frames": len(af) - split,
                     "train_mse": round(acb.mse(af[:split]), 6),
                     "holdout_mse": round(acb.mse(af[split:]), 6)}
    zv = np.load(os.path.join(HERE, "native_vq_real_video_codebook.npz"))
    vcb = KMeansCodebook(k=16); vcb.codebook = zv["video_codebook"]
    pairs = []
    for i, fr in enumerate(frames):
        t = i / 24.0; ai = int(t * 100)
        if ai >= len(acodes): break
        patches = image_patches(fr)
        j = (i * 37) % len(patches)
        vc = int(vcb.encode(patches[j][None, :])[0])
        pairs.append({"frame": i, "time": t, "video_code": vc,
                      "audio_code": int(acodes[ai]), "patch_idx": j})
    np.savez_compressed(os.path.join(HERE, "field_real_av_v91_audio_codebook.npz"),
                        audio_codebook=acb.codebook)
    return pairs, audio_metrics, len(acodes)


def main():
    torch.set_num_threads(4); t0 = time.time()
    pairs, audio_metrics, n_aframes = load_pairs_v91()
    distinct = sorted(set(p["video_code"] for p in pairs))
    res = {"prereg": "field_real_av_v91_preregistration.md", "seeds": SEEDS,
           "source_video": VIDEO_PATH, "frames_decoded": 1200, "audio_frames": n_aframes,
           "distinct_video_codes": len(distinct), "distinct_code_list": distinct,
           "sample_count": len(pairs), "audio_codebook": audio_metrics,
           "steps": 800, "batch": 32, "eval_n": 200, "random_baseline": 1 / 16,
           "criterion": "distinct video codes >=8; read/write mean >= .80 and every seed >= .70; no NaN",
           "v9_preserved": "field_real_av_results.json", "runs": [], "passed": False}
    eval_rng = np.random.default_rng(20261720)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = DynamicGeneralReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(800):
            x, m, y = make_batch(rng, pairs, 32)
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
        ev = [eval_episode(model, eval_rng, pairs) for _ in range(200)]
        row = {"seed": seed, "nan": nan, "params": sum(p.numel() for p in model.parameters()),
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "read_acc": round(sum(e["read_ok"] for e in ev) / 200, 4),
               "write_acc": round(sum(e["write_ok"] for e in ev) / 200, 4),
               "conf": round(float(np.mean([e["write_conf"] for e in ev])), 5),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_real_av_v91_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback / reload on seed1 (same protocol as v9)
    model = DynamicGeneralReadModel(d=48)
    sd_path = os.path.join(HERE, "field_real_av_v91_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261730); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng, pairs)
        if e["write_conf"] < 0.90: continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ps = e["meta"]["pairs"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY)
        fld.append("video", "query_key", ps[ni]["video_code"])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == AUDIO_OFF + ps[ni]["audio_code"]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_real_av_v91_field.json")); saved = True
    model2 = DynamicGeneralReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_real_av_v91_field.json"}
    res["reload_exact"] = reload_exact
    res["mean_read"] = round(float(np.mean([r["read_acc"] for r in res["runs"]])), 4)
    res["mean_write"] = round(float(np.mean([r["write_acc"] for r in res["runs"]])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(len(distinct) >= 8 and res["mean_read"] >= .80 and
                         min(r["read_acc"] for r in res["runs"]) >= .70 and
                         res["mean_write"] >= .80 and min(r["write_acc"] for r in res["runs"]) >= .70 and
                         finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v9.1 real preview video sampled-patch code -> real same-time audio code; audio codebook from the video's own audio; "
                   "4-pair toy; general masked read + fast/slow; no caption/teacher/page table; toy only; no release.")
    open(os.path.join(HERE, "field_real_av_v91_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
