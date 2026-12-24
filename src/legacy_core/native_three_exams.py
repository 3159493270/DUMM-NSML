# -*- coding: utf-8 -*-
"""native_three_exams.py: 同一辆 NativeFieldDyn 上的三卷摸底/考试适配（画猫 / 感受太阳 / 多模态看视频听音乐）。
Uses existing checkpoint (ckpt_media_four/seed20261221_cycle2.pt); exam adapters, no weight update.
Pre-registration: DLMPA-三卷同车-预注册-20261221.md. Toy baseline; not AGI/large-model."""
import json, os, sys, math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_unified_dyn as D

OUT = os.path.join(HERE, "native_three_exams_results.json")
CKPT = os.path.join(HERE, "ckpt_media_four", "seed20261221_cycle2.pt")
THRESH = 150


def img_bits(path, size=32):
    a = np.asarray(Image.open(path).convert("L").resize((size, size)), dtype=np.float32)
    return (a < THRESH).astype(np.int64).reshape(-1)


def bits_metrics(pred, target):
    p = np.asarray(pred, dtype=np.int64); t = np.asarray(target, dtype=np.int64)
    acc = float((p == t).mean())
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum()); fn = int(((p == 0) & (t == 1)).sum())
    iou = float(tp / max(1, tp + fp + fn)); exact = bool((p == t).all())
    return {"bit_acc": round(acc, 4), "iou": round(iou, 4), "exact": exact,
            "ones_pred": int(p.sum()), "ones_target": int(t.sum())}


def gen_bits(m, prompt_ids, n=1024, allowed=(0, 1)):
    m.eval()
    m.field_ids = torch.tensor(prompt_ids, dtype=torch.long)
    out = []
    with torch.no_grad():
        for _ in range(n):
            logits = m._op(m._ctx())[-1]
            allowed_t = torch.tensor(allowed, dtype=torch.long)
            nxt = int(allowed_t[torch.argmax(logits[allowed_t])].item())
            out.append(nxt)
            m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
    return out


def gen_text(m, prompt_ids, max_new=24):
    m.eval()
    m.field_ids = torch.tensor(prompt_ids, dtype=torch.long)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            logits = m._op(m._ctx())[-1]
            nxt = int(torch.argmax(logits[:256]).item())   # label bytes only (0..255)
            out.append(nxt)
            m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
            if nxt == 0: break
    return out


def main():
    torch.manual_seed(20261221)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    st = ckpt["model"]
    m = D.NativeFieldDyn()
    h = int(st["dyn_in"].shape[0])
    with torch.no_grad():
        m.dyn_in = torch.nn.Parameter(torch.empty(h, N.D))
        m.dyn_out = torch.nn.Parameter(torch.empty(N.D, h))
        m.dyn_active = torch.zeros(h, dtype=torch.bool)
        m.dyn_usage = torch.zeros(h)
        m.field_ids = torch.zeros_like(st["field_ids"])
    m.load_state_dict(st)
    m.eval()
    cat_target = img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sun_target = img_bits(os.path.join(HERE, "sun_emoji.png"))
    prompt_cat = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    prompt_sun = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    print("loaded", CKPT, "cycle", ckpt.get("cycle"), "active", int(m.dyn_active.sum()), flush=True)

    # 1) 画猫：题面“画猫” -> 1024 位
    cat_pred = gen_bits(m, prompt_cat, 1024)
    cat_res = bits_metrics(cat_pred, cat_target)
    cat_res["baseline_majority_zero_acc"] = round(float((cat_target == 0).mean()), 4)
    print("cat", cat_res, flush=True)

    # 2) 感受：写“这是太阳”+太阳位进内部 field，再读 1024 位；memoff 清场对照
    write_sun = prompt_sun + [N.TAG_IMAGE] + [int(x) for x in sun_target] + [N.EOS]
    m.field_ids = torch.zeros(0, dtype=torch.long); m.field_ids = torch.tensor(write_sun, dtype=torch.long)
    # read: append query to existing field, generate without resetting field
    m.field_ids = torch.cat([m.field_ids, torch.tensor(prompt_sun, dtype=torch.long)], 0)
    sun_pred_full = []
    with torch.no_grad():
        for _ in range(1024):
            logits = m._op(m._ctx())[-1]
            nxt = int(torch.argmax(logits[[0, 1]]).item()); sun_pred_full.append(nxt)
            m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
    sun_full = bits_metrics(sun_pred_full, sun_target)
    sun_off = bits_metrics(gen_bits(m, prompt_sun, 1024), sun_target)  # memoff: no sun write
    sun_res = {"full": sun_full, "memoff": sun_off,
               "baseline_majority_zero_acc": round(float((sun_target == 0).mean()), 4),
               "full_minus_memoff_bit_acc": round(sun_full["bit_acc"] - sun_off["bit_acc"], 4)}
    print("sun", sun_res, flush=True)

    # 3) 多模态：给音乐/视频/图像 dev 卡片，生成标签；label exact
    dev_by = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        dev_by[mod] = [(tag, c) for c in cards if c.get("split") == "dev"]
    mm = {}
    for mod, items in dev_by.items():
        exact = 0; samples = []
        for tag, c in items:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            prompt = [tag] + toks + [N.EOS, N.TAG_TEXT]
            got_ids = gen_text(m, prompt, max_new=24)
            got = bytes([x for x in got_ids if 0 <= x < 256]).decode("utf-8", errors="ignore").strip("\x00 ")
            want = str(c.get("title", ""))
            if got == want: exact += 1
            if len(samples) < 3: samples.append({"want": want, "got": got})
        mm[mod] = {"n": len(items), "exact": round(exact / max(1, len(items)), 4), "samples": samples}
    mm["mean_exact"] = round(sum(mm[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
    # text dev CE (same next-token eval as before)
    tag_t, fn_t = N.MOD["text"]
    tcards = json.load(open(os.path.join(N.V12, fn_t), encoding="utf-8")).get("cards", [])
    dev_text = []
    for c in tcards:
        if c.get("split") != "dev": continue
        toks = list(c.get("text", "").encode("utf-8"))[:128]
        if toks: dev_text.append([tag_t] + toks + [N.EOS])
    m.eval(); ce = []
    with torch.no_grad():
        for seq in dev_text:
            m.field_ids = torch.zeros(0, dtype=torch.long)
            t = torch.tensor(seq[:64], dtype=torch.long)
            lg, tg = m.eval_chunk(t); ce.append(float(F.cross_entropy(lg, tg)))
    mm["text_dev_ce"] = round(sum(ce) / max(1, len(ce)), 4)
    print("mm", mm, flush=True)

    res = {"note": "Three exams on SAME NativeFieldDyn checkpoint (cycle2 MediaFour); exam adapters; 摸底 baseline; no weight update; honest gaps noted",
           "pre_registration": "DLMPA-三卷同车-预注册-20261221.md",
           "checkpoint": CKPT, "checkpoint_cycle": ckpt.get("cycle"),
           "active_neurons": int(m.dyn_active.sum()),
           "cat": cat_res, "feeling_sun": sun_res,
           "multimodal": mm,
           "caveats": ["cat/sun are prompt->1024-bit generation, not CatGPT/SunProbe old-model scores",
                       "sun uses field write of sun tokens then read; current model has no keyed read gate, so this is a same-car baseline not the old SunProbe",
                       "multimodal label exam uses title labels; current car has no task-specific label training yet"]}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
