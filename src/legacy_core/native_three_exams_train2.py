# -*- coding: utf-8 -*-
"""native_three_exams_train2.py: per-task education + replay on SAME NativeFieldDyn; re-test three exams.
Pre-registration: DLMPA-三卷同车-教育2-预注册-20261221.md."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T

BASE = T.BASE_CKPT
NEW_CKPT = os.path.join(HERE, "ckpt_three_exams", "seed20261221_trained2.pt")
OUT = os.path.join(HERE, "native_three_exams_trained2_results.json")
SEED = 20261221
CHUNK = 64


def cat_seq():
    bits = T.E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    return [N.TAG_TEXT] + list("画猫".encode("utf-8")) + [int(x) for x in bits] + [N.EOS]


def sun_seq():
    bits = T.E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    return [N.TAG_TEXT] + list("这是太阳".encode("utf-8")) + [int(x) for x in bits] + [N.EOS]


def mm_seqs():
    seqs = []
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        for c in cards:
            if c.get("split") != "train": continue
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            lab = list(str(c.get("title", "")).encode("utf-8"))
            if toks and lab:
                seqs.append([tag] + toks + [N.EOS, N.TAG_TEXT] + lab + [N.EOS])
    return seqs


def train_steps(m, seqs, steps, tag):
    data = torch.tensor([t for s in seqs for t in s], dtype=torch.long)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    pos = 0; losses = []; m.train(); t0 = time.time()
    for step in range(1, steps + 1):
        if pos + CHUNK > len(data):
            pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        logits, target = m.train_chunk(chunk)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 300 == 0:
            print(f"[{tag}] step {step} loss {sum(losses[-300:])/300:.4f} active {int(m.dyn_active.sum())}", flush=True)
    return {"steps": steps, "loss_first": round(losses[0], 4), "loss_last100": round(sum(losses[-100:]) / 100, 4),
            "data_tokens": len(data), "elapsed_s": round(time.time() - t0, 1)}


def text_ce(m):
    tag_t, fn_t = N.MOD["text"]; cards = json.load(open(os.path.join(N.V12, fn_t), encoding="utf-8")).get("cards", [])
    ce = []; m.eval()
    with torch.no_grad():
        for c in cards:
            if c.get("split") != "dev": continue
            toks = list(c.get("text", "").encode("utf-8"))[:128]
            if not toks: continue
            m.field_ids = torch.zeros(0, dtype=torch.long)
            lg, tg = m.eval_chunk(torch.tensor([tag_t] + toks + [N.EOS], dtype=torch.long)[:64])
            ce.append(float(F.cross_entropy(lg, tg)))
    return round(sum(ce) / max(1, len(ce)), 4)


def snap(m):
    return {"cat": T.eval_cat(m), "feeling_sun": T.eval_sun(m), "multimodal": T.eval_mm(m), "text_dev_ce": text_ce(m)}


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    cs, ss, ms = cat_seq(), sun_seq(), mm_seqs()
    res = {"note": "per-task education + replay on same NativeFieldDyn; 3-exam retest; 1 seed; baseline cycle2",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "pre_registration": "DLMPA-三卷同车-教育2-预注册-20261221.md",
           "base": snap(m), "stages": []}
    print("base", {k: (res["base"][k].get("bit_acc") if isinstance(res["base"][k], dict) and "bit_acc" in res["base"][k] else res["base"][k].get("overall_token_acc", res["base"][k].get("mean_exact"))) for k in ("cat", "feeling_sun", "multimodal")}, flush=True)

    # 1) 画猫 800
    s1 = train_steps(m, [cs] * 20, 800, "cat"); r1 = snap(m)
    res["stages"].append({"name": "cat_train", "train": s1, "exam": r1})
    print("after cat", r1["cat"], r1["multimodal"]["mean_exact"], r1["text_dev_ce"], flush=True)
    # 2) 感受 800（猫回放）
    s2 = train_steps(m, [ss] * 20 + [cs] * 4, 800, "sun"); r2 = snap(m)
    res["stages"].append({"name": "sun_train", "train": s2, "exam": r2})
    print("after sun", r2["cat"], r2["feeling_sun"], r2["text_dev_ce"], flush=True)
    # 3) 多模态 1200（猫/太阳回放）
    s3 = train_steps(m, ms * 8 + [cs] * 4 + [ss] * 4, 1200, "mm"); r3 = snap(m)
    res["stages"].append({"name": "mm_train", "train": s3, "exam": r3})
    print("after mm", r3, flush=True)

    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict()}, NEW_CKPT)
    res["final"] = r3; res["active_neurons"] = int(m.dyn_active.sum()); res["total_neurons_bank"] = int(m.dyn_in.shape[0])
    res["grow_events"] = m.grow_events; res["prune_events"] = m.prune_events
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"base": res["base"], "final": res["final"], "active": res["active_neurons"],
        "grow": res["grow_events"], "prune": res["prune_events"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
