# -*- coding: utf-8 -*-
"""native_field_media_four_projects.py: feed expanded multi-type media materials, train, exam, baseline
on the same NativeFieldDyn (v0.3, no HMAX upper limit). Four projects: 摸底/喂养/教育/测试(考试).
Pre-registered: DLMPA-MediaFour-预注册-20261221.md."""
import json, os, sys, time, random, wave, math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_unified_dyn as D

OUT = os.path.join(HERE, "native_field_media_four_projects_results.json")
SEEDS = [20261221, 20261222, 20261223]
CYCLES, STEPS_PER_CYCLE, CHUNK, CONTEXT = 16, 250, 64, 64
OVERALL_ABS, MODALITY_ABS = 0.10, 0.25  # 他给的办法：大异常（好/坏）就停
CKPT_DIR = os.path.join(HERE, "ckpt_media_four")
MOD_TAG = {N.TAG_IMAGE: "image", N.TAG_MUSIC: "music", N.TAG_VIDEO: "video", N.TAG_TEXT: "text"}


def encode_image(path):
    a = np.asarray(Image.open(path).convert("L").resize((24, 24)), dtype=np.float32) / 255.0
    p = a.reshape(4, 6, 4, 6); toks = []
    for r in range(4):
        for c in range(4):
            q = p[r, :, c, :]; rs = float(np.std(q.mean(1))); cs = float(np.std(q.mean(0)))
            o = 3 if (rs > .05 and cs > .05) else 1 if (rs > cs and rs > .05) else 2 if (cs > rs and cs > .05) else 0
            toks.append(int(np.clip(round(float(q.mean()) * 15), 0, 15)) * 4 + o)
    return toks


def encode_audio(path):
    w = wave.open(path, "rb"); n = w.getnframes(); raw = w.readframes(n); w.close()
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 125); toks = []
    for fr in x:
        sp = np.abs(np.fft.rfft(fr)); b = int(np.argmax(sp[1:])) if len(sp) > 1 else 0
        toks.append(64 + min(b, 61))
    return toks


def card_seqs(m, split):
    tag, fn = N.MOD[m]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    out = []
    for c in cards:
        if c.get("split") != split: continue
        if m == "text":
            toks = list(c.get("text", "").encode("utf-8"))[:128]
        else:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
        if toks: out.append([tag] + toks + [N.EOS])
    return out


def build_media():
    train = []
    stats = {"card_train": {}, "raw_image": 0, "raw_audio": 0, "sketch_image": 0, "exam_dev": 0}
    for m in ("image", "music", "video", "text"):
        ss = card_seqs(m, "train"); train += ss; stats["card_train"][m] = len(ss)
    img_dir = os.path.join(N.ROOT, "materials_v12", "images")
    for fn in sorted(os.listdir(img_dir)):
        if fn.endswith(".png"):
            train.append([N.TAG_IMAGE] + encode_image(os.path.join(img_dir, fn)) + [N.EOS]); stats["raw_image"] += 1
    aud_dir = os.path.join(N.ROOT, "materials_v12", "audio")
    for fn in sorted(os.listdir(aud_dir)):
        if fn.endswith(".wav"):
            train.append([N.TAG_MUSIC] + encode_audio(os.path.join(aud_dir, fn)) + [N.EOS]); stats["raw_audio"] += 1
    sketch_dir = os.path.join(N.ROOT, "教材", "sketches")
    if os.path.isdir(sketch_dir):
        for fn in sorted(os.listdir(sketch_dir)):
            if fn.endswith(".png"):
                train.append([N.TAG_IMAGE] + encode_image(os.path.join(sketch_dir, fn)) + [N.EOS]); stats["sketch_image"] += 1
    dev = []
    for m in ("image", "music", "video", "text"): dev += card_seqs(m, "dev")
    stats["exam_dev"] = len(dev)
    return train, dev, stats


def eval_seqs(m, seqs, device, mem_on=True):
    """他给的办法：full（读当前内部 field 记忆）vs memoff（清空 field）只 eval，不写不更新。"""
    m.eval(); out = {}
    saved = m.field_ids.clone()
    mem = saved[-CONTEXT:].clone() if mem_on else torch.zeros(0, dtype=torch.long)
    with torch.no_grad():
        for seq in seqs:
            tag = seq[0]; mod = MOD_TAG.get(tag, str(tag))
            t = torch.tensor(seq[:CHUNK], dtype=torch.long, device=device)
            if len(t) < 2: continue
            m.field_ids = mem.clone()          # full 读 field 记忆；memoff 空场
            lg, tg = m.eval_chunk(t)
            loss = float(F.cross_entropy(lg, tg)); acc = float((lg.argmax(-1) == tg).float().mean())
            r = out.setdefault(mod, {"loss": 0.0, "acc": 0.0, "n": 0})
            r["loss"] += loss; r["acc"] += acc; r["n"] += 1
    m.field_ids = saved
    for r in out.values():
        r["loss"] = round(r["loss"] / r["n"], 4); r["acc"] = round(r["acc"] / r["n"], 4)
    n = max(1, sum(r["n"] for r in out.values()))
    return {"overall_loss": round(sum(r["loss"] * r["n"] for r in out.values()) / n, 4),
            "overall_token_acc": round(sum(r["acc"] * r["n"] for r in out.values()) / n, 4),
            "per_mod": out}


def main():
    device = torch.device("cpu")
    train_seqs, dev_seqs, stats = build_media()
    train_data = torch.tensor([t for s in train_seqs for t in s], dtype=torch.long)
    probe = []
    for tag in (N.TAG_IMAGE, N.TAG_MUSIC, N.TAG_VIDEO, N.TAG_TEXT):
        probe += [s for s in train_seqs if s and s[0] == tag][:16]
    print("stats", json.dumps(stats, ensure_ascii=False), "train_seqs", len(train_seqs),
          "train_tokens", len(train_data), "dev_seqs", len(dev_seqs), "probe_seqs", len(probe), flush=True)
    res = {"note": "Expanded multi-type media feed on NativeFieldDyn v0.3 no HMAX; his test method: 摸底 full/memoff -> 喂养+教育 -> 考试 full/memoff; anomaly stop thresholds overall .10 / modality .25; 3 seeds",
           "pre_registration": "DLMPA-MediaFour-预注册-20261221.md",
           "test_method": "full/memoff; anomaly stop overall>=.10 or modality>=.25; stop whole job and save",
           "thresholds": {"overall_abs": OVERALL_ABS, "modality_abs": MODALITY_ABS},
           "data_stats": stats, "train_seqs": len(train_seqs), "train_tokens": int(train_data.shape[0]),
           "dev_seqs": len(dev_seqs), "probe_seqs": len(probe), "device": str(device),
           "seeds": SEEDS, "cycles": CYCLES, "steps_per_cycle": STEPS_PER_CYCLE, "no_upper_limit": True,
           "modalities": ["image", "music", "video", "text"], "runs": [], "stopped": False, "anomaly": None}
    os.makedirs(CKPT_DIR, exist_ok=True)
    global_stopped = False
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m = D.NativeFieldDyn().to(device)
        opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen_version = m.param_version
        pos = 0; losses = []; t0 = time.time()
        run = {"seed": seed, "cycles": [], "feed_tokens": 0, "educate_steps": 0, "stopped": False, "anomaly": None}
        for cyc in range(1, CYCLES + 1):
            base_full = eval_seqs(m, probe, device, True)    # 摸底 full（读 field）
            base_off = eval_seqs(m, probe, device, False)    # 摸底 memoff（空场）
            m.train()
            for _ in range(STEPS_PER_CYCLE):
                if pos + CHUNK > len(train_data):
                    pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
                chunk = train_data[pos:pos + CHUNK]; pos += CHUNK
                logits, target = m.train_chunk(chunk)        # 喂养 + 教育（同一场）
                loss = F.cross_entropy(logits, target)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                if m.param_version != seen_version:
                    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen_version = m.param_version
                losses.append(float(loss.detach())); run["feed_tokens"] += len(chunk); run["educate_steps"] += 1
            test_full = eval_seqs(m, dev_seqs, device, True)  # 考试 full
            test_off = eval_seqs(m, dev_seqs, device, False)  # 考试 memoff
            active = int(m.dyn_active.sum())
            entry = {"cycle": cyc, "baseline_full": base_full, "baseline_off": base_off,
                     "exam_full": test_full, "exam_off": test_off,
                     "active_neurons": active, "total_neurons_bank": int(m.dyn_in.shape[0]),
                     "active_synapses": active * (2 * N.D),
                     "grow_events": m.grow_events, "prune_events": m.prune_events,
                     "field_tokens": int(m.field_ids.numel()),
                     "feed_tokens_total": run["feed_tokens"], "educate_steps_total": run["educate_steps"]}
            prev = run["cycles"][-1] if run["cycles"] else None
            if prev is not None:
                d_all = round(test_full["overall_token_acc"] - prev["exam_full"]["overall_token_acc"], 4)
                d_mod = {k: round(test_full["per_mod"].get(k, {}).get("acc", 0.0) -
                                  prev["exam_full"]["per_mod"].get(k, {}).get("acc", 0.0), 4)
                         for k in ("image", "music", "video", "text")}
                entry["delta_overall"] = d_all; entry["delta_mod"] = d_mod
                anomaly = None
                if not (math.isfinite(test_full["overall_loss"]) and math.isfinite(test_off["overall_loss"])):
                    anomaly = "nonfinite"
                elif abs(d_all) >= OVERALL_ABS:
                    anomaly = "good_overall" if d_all > 0 else "bad_overall"
                else:
                    for k, d in d_mod.items():
                        if abs(d) >= MODALITY_ABS:
                            anomaly = ("good_" if d > 0 else "bad_") + k; break
                if anomaly:
                    entry["anomaly"] = anomaly
                    run["stopped"] = True; run["anomaly"] = anomaly
                    global_stopped = True; res["stopped"] = True; res["anomaly"] = anomaly
            run["cycles"].append(entry)
            torch.save({"seed": seed, "cycle": cyc, "model": m.state_dict(),
                        "optimizer": opt.state_dict()}, os.path.join(CKPT_DIR, f"seed{seed}_cycle{cyc}.pt"))
            print(f"seed {seed} cyc {cyc} base_full {base_full['overall_token_acc']} base_off {base_off['overall_token_acc']} "
                  f"exam_full {test_full['overall_token_acc']} exam_off {test_off['overall_token_acc']} "
                  f"exam_full_loss {test_full['overall_loss']} active {active} grow {m.grow_events} prune {m.prune_events}"
                  + (f" ANOMALY {run['anomaly']}" if run["anomaly"] else ""), flush=True)
            if run["stopped"]: break
        run["state_dict_has_field_ids"] = "field_ids" in m.state_dict()
        run["state_dict_has_dyn_active"] = "dyn_active" in m.state_dict()
        run["final_params"] = sum(p.numel() for p in m.parameters())
        run["elapsed_s"] = round(time.time() - t0, 1)
        res["runs"].append(run)
        last = run["cycles"][-1]
        print("DONE", seed, {"last_cycle": last["cycle"], "exam_full_acc": last["exam_full"]["overall_token_acc"],
                             "exam_off_acc": last["exam_off"]["overall_token_acc"],
                             "active": last["active_neurons"], "final_params": run["final_params"],
                             "anomaly": run["anomaly"]}, flush=True)
        if global_stopped: break
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"stopped": res["stopped"], "anomaly": res["anomaly"],
        "data_stats": stats, "train_seqs": len(train_seqs), "train_tokens": int(train_data.shape[0]),
        "runs": [{"seed": r["seed"], "final_params": r["final_params"], "stopped": r["stopped"], "anomaly": r["anomaly"],
                  "cycles": [{"cycle": e["cycle"], "base_full": e["baseline_full"]["overall_token_acc"],
                              "base_off": e["baseline_off"]["overall_token_acc"],
                              "exam_full": e["exam_full"]["overall_token_acc"],
                              "exam_off": e["exam_off"]["overall_token_acc"],
                              "exam_full_loss": e["exam_full"]["overall_loss"],
                              "active_neurons": e["active_neurons"], "grow": e["grow_events"], "prune": e["prune_events"],
                              "delta_overall": e.get("delta_overall"), "delta_mod": e.get("delta_mod"),
                              "anomaly": e.get("anomaly")}
                             for e in r["cycles"]]} for r in res["runs"]]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
