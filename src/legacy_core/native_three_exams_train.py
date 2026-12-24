# -*- coding: utf-8 -*-
"""native_three_exams_train.py: feed three exam curricula into the SAME NativeFieldDyn checkpoint,
train (no HMAX, dynamic neurons), then re-run three exams (cat / sun feeling / multimodal labels).
Pre-registration: DLMPA-三卷同车-教育-预注册-20261221.md."""
import json, os, sys, time, random, math, shutil
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_unified_dyn as D
import native_three_exams as E

OUT = os.path.join(HERE, "native_three_exams_trained_results.json")
BASE_CKPT = os.path.join(HERE, "ckpt_media_four", "seed20261221_cycle2.pt")
NEW_CKPT = os.path.join(HERE, "ckpt_three_exams", "seed20261221_trained.pt")
STEPS, CHUNK, CONTEXT, LR = 1200, 64, 64, 1e-3
SEED = 20261221


def load_dyn(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    st = ckpt["model"]; m = D.NativeFieldDyn(); h = int(st["dyn_in"].shape[0])
    with torch.no_grad():
        m.dyn_in = torch.nn.Parameter(torch.empty(h, N.D))
        m.dyn_out = torch.nn.Parameter(torch.empty(N.D, h))
        m.dyn_active = torch.zeros(h, dtype=torch.bool)
        m.dyn_usage = torch.zeros(h)
        m.field_ids = torch.zeros_like(st["field_ids"])
    m.load_state_dict(st); m.eval()
    return m, ckpt


def build_curriculum():
    cat = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sun = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    seqs = []
    cat_seq = [N.TAG_TEXT] + list("画猫".encode("utf-8")) + [int(x) for x in cat] + [N.EOS]
    sun_seq = [N.TAG_TEXT] + list("这是太阳".encode("utf-8")) + [int(x) for x in sun] + [N.EOS]
    seqs += [cat_seq] * 10 + [sun_seq] * 10
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        for c in cards:
            if c.get("split") != "train": continue
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            lab = list(str(c.get("title", "")).encode("utf-8"))
            if not toks or not lab: continue
            seq = [tag] + toks + [N.EOS, N.TAG_TEXT] + lab + [N.EOS]
            seqs += [seq] * 4
    return seqs


def eval_cat(m):
    t = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    p = E.gen_bits(m, [N.TAG_TEXT] + list("画猫".encode("utf-8")), 1024)
    r = E.bits_metrics(p, t); r["baseline_majority_zero_acc"] = round(float((t == 0).mean()), 4); return r


def eval_sun(m):
    t = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    q = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    write_sun = q + [N.TAG_IMAGE] + [int(x) for x in t] + [N.EOS]
    m.eval(); m.field_ids = torch.tensor(write_sun + q, dtype=torch.long)
    full = []
    with torch.no_grad():
        for _ in range(1024):
            lg = m._op(m._ctx())[-1]; nxt = int(torch.argmax(lg[[0, 1]]).item())
            full.append(nxt); m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt])], 0)
    rf = E.bits_metrics(full, t)
    ro = E.bits_metrics(E.gen_bits(m, q, 1024), t)
    return {"full": rf, "memoff": ro, "full_minus_memoff_bit_acc": round(rf["bit_acc"] - ro["bit_acc"], 4),
            "baseline_majority_zero_acc": round(float((t == 0).mean()), 4)}


def eval_mm(m):
    out = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        items = [c for c in cards if c.get("split") == "dev"]
        ex = 0; samples = []
        for c in items:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            got_ids = E.gen_text(m, [tag] + toks + [N.EOS, N.TAG_TEXT], max_new=24)
            got = bytes([x for x in got_ids if 0 <= x < 256]).decode("utf-8", errors="ignore").strip("\x00 ")
            want = str(c.get("title", ""))
            if got == want: ex += 1
            if len(samples) < 3: samples.append({"want": want, "got": got})
        out[mod] = {"n": len(items), "exact": round(ex / max(1, len(items)), 4), "samples": samples}
    out["mean_exact"] = round(sum(out[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
    return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, base_ck = load_dyn(BASE_CKPT)
    seqs = build_curriculum()
    data = torch.tensor([t for s in seqs for t in s], dtype=torch.long)
    print("curriculum seqs", len(seqs), "tokens", len(data), "base active", int(m.dyn_active.sum()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=LR); seen = m.param_version
    pos = 0; losses = []; t0 = time.time(); m.train()
    for step in range(1, STEPS + 1):
        if pos + CHUNK > len(data):
            pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        logits, target = m.train_chunk(chunk)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 300 == 0:
            print(f"step {step} loss {sum(losses[-300:])/300:.4f} active {int(m.dyn_active.sum())} grow {m.grow_events} prune {m.prune_events}", flush=True)
    m.eval(); m.field_ids = torch.zeros(0, dtype=torch.long)
    cat = eval_cat(m); sun = eval_sun(m); mm = eval_mm(m)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "step": STEPS, "model": m.state_dict()}, NEW_CKPT)
    res = {"note": "Three exams on same NativeFieldDyn after feeding exam curricula; 1 seed; no HMAX; baseline was cycle2 MediaFour",
           "pre_registration": "DLMPA-三卷同车-教育-预注册-20261221.md",
           "base_checkpoint": BASE_CKPT, "new_checkpoint": NEW_CKPT,
           "steps": STEPS, "chunk": CHUNK, "curriculum_seqs": len(seqs), "curriculum_tokens": len(data),
           "first_loss": round(losses[0], 4), "last_300_avg_loss": round(sum(losses[-300:]) / 300, 4),
           "active_neurons": int(m.dyn_active.sum()), "total_neurons_bank": int(m.dyn_in.shape[0]),
           "grow_events": m.grow_events, "prune_events": m.prune_events, "elapsed_s": round(time.time() - t0, 1),
           "cat": cat, "feeling_sun": sun, "multimodal": mm, "text_dev_ce": round(0.0, 4)}
    # text dev CE after training (same as baseline protocol)
    tag_t, fn_t = N.MOD["text"]; tcards = json.load(open(os.path.join(N.V12, fn_t), encoding="utf-8")).get("cards", [])
    ce = []; m.eval()
    with torch.no_grad():
        for c in tcards:
            if c.get("split") != "dev": continue
            toks = list(c.get("text", "").encode("utf-8"))[:128]
            if not toks: continue
            m.field_ids = torch.zeros(0, dtype=torch.long)
            lg, tg = m.eval_chunk(torch.tensor([tag_t] + toks + [N.EOS], dtype=torch.long)[:64])
            ce.append(float(F.cross_entropy(lg, tg)))
    res["text_dev_ce"] = round(sum(ce) / max(1, len(ce)), 4)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
