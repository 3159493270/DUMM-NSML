# -*- coding: utf-8 -*-
"""Pre-registered v9: real video frame patch code -> real video audio frame code
at the same timestamp, in ONE flat unified field; general read + fast/slow. Toy only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import av

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE
from field_v8_train import DynamicGeneralReadModel
from field_general_read_train import field_from_arrays
from native_vq_tokenizer import KMeansCodebook, image_patches, audio_frames
import native_vq_real_video_demo as rv
import native_vq_real_demo as rd

SEEDS = [20261701, 20261702, 20261703]
VIDEO_OFF = OFFSET["video"]; AUDIO_OFF = OFFSET["audio"]
QUERY = 63; VIDEO_MID = MODALITY_IDS["video"]; AUDIO_MID = MODALITY_IDS["audio"]
VIDEO_PATH = os.path.join(rv.VID_DIR, "preview", "vol1-50s-preview.mp4")


def load_audio_11k(path):
    c = av.open(path); ast = c.streams.audio[0]
    res = av.AudioResampler(format="s16", layout="mono", rate=11025); out = []
    for fr in c.decode(ast):
        for o in res.resample(fr):
            out.append(o.to_ndarray().reshape(-1))
    c.close()
    return np.concatenate(out).astype(np.float32) / 32768.0


def load_pairs():
    frames = rv.load_frames(VIDEO_PATH, 1200, 64)
    audio = load_audio_11k(VIDEO_PATH)
    af = audio_frames(audio, frame_len=110)
    zv = np.load(os.path.join(HERE, "native_vq_real_video_codebook.npz"))
    za = np.load(os.path.join(HERE, "native_vq_real_codebooks.npz"))
    vcb = KMeansCodebook(k=16); vcb.codebook = zv["video_codebook"]
    acb = KMeansCodebook(k=16); acb.codebook = za["audio_codebook"]
    # audio frame codes for all frames
    acodes = acb.encode(af).astype(np.int64)
    pairs = []
    for i, fr in enumerate(frames):
        t = i / 24.0
        ai = int(t * 100)
        if ai >= len(acodes): break
        patch = image_patches(fr)
        center = patch[len(patch) // 2]
        vc = int(vcb.encode(center[None, :])[0])
        ac = int(acodes[ai])
        pairs.append({"frame": i, "time": t, "video_code": vc, "audio_code": ac})
    return pairs, len(frames), len(acodes)


def make_episode(rng, pairs, n=4):
    by_v = {}
    for p in pairs:
        by_v.setdefault(p["video_code"], []).append(p)
    vcs = list(by_v.keys())
    if len(vcs) < n:
        raise RuntimeError("not enough distinct video codes: %d" % len(vcs))
    chosen_v = rng.choice(vcs, n, replace=False).tolist()
    chosen = [by_v[v][int(rng.integers(0, len(by_v[v])))] for v in chosen_v]
    qi = int(rng.integers(0, n))
    seq, mods = [], []
    for p in chosen:
        seq += [VIDEO_OFF + p["video_code"], AUDIO_OFF + p["audio_code"]]
        mods += [VIDEO_MID, AUDIO_MID]
    seq.append(QUERY); mods.append(MODALITY_IDS["text"])
    seq.append(VIDEO_OFF + chosen[qi]["video_code"]); mods.append(VIDEO_MID)
    target = AUDIO_OFF + chosen[qi]["audio_code"]
    return seq, mods, target, {"pairs": chosen, "qi": qi}


def make_batch(rng, pairs, n=32):
    rows = [make_episode(rng, pairs, 4) for _ in range(n)]
    return (torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
            torch.tensor([r[2] for r in rows]))


def eval_episode(model, rng, pairs):
    seq, mods, target, meta = make_episode(rng, pairs, 4)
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
    pairs, n_frames, n_aframes = load_pairs()
    res = {"prereg": "field_real_av_preregistration.md", "seeds": SEEDS,
           "source_video": VIDEO_PATH, "frames_decoded": n_frames, "audio_frames": n_aframes,
           "distinct_video_codes": len(set(p["video_code"] for p in pairs)),
           "sample_count": len(pairs), "steps": 800, "batch": 32, "eval_n": 200,
           "random_baseline": 1 / 16,
           "criterion": "read/write mean >= .80 and every seed >= .70; no NaN",
           "runs": [], "passed": False}
    eval_rng = np.random.default_rng(20261700)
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
        torch.save(model.state_dict(), os.path.join(HERE, "field_real_av_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback / next-turn on seed1
    model = DynamicGeneralReadModel(d=48)
    sd_path = os.path.join(HERE, "field_real_av_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261710); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng, pairs)
        if e["write_conf"] < 0.90: continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ps = e["meta"]["pairs"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY)
        p = ps[ni]; fld.append("video", "query_key", p["video_code"])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == AUDIO_OFF + ps[ni]["audio_code"]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_real_av_field.json")); saved = True
    model2 = DynamicGeneralReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_real_av_field.json"}
    res["reload_exact"] = reload_exact
    res["mean_read"] = round(float(np.mean([r["read_acc"] for r in res["runs"]])), 4)
    res["mean_write"] = round(float(np.mean([r["write_acc"] for r in res["runs"]])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(res["mean_read"] >= .80 and min(r["read_acc"] for r in res["runs"]) >= .70 and
                         res["mean_write"] >= .80 and min(r["write_acc"] for r in res["runs"]) >= .70 and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("Real preview video frame patch code -> real same-time audio frame code; 4-pair toy; "
                   "general masked read + fast/slow + writeback; no caption/teacher/page table; toy only; no release.")
    open(os.path.join(HERE, "field_real_av_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
