# -*- coding: utf-8 -*-
"""native_r2_exams_controls.py: R2 three exams (cat / feeling sun / multimodal labels)
on the SAME current NativeFieldDyn checkpoint, with 4 inference controls:
full / memoff(no prior field) / dynoff(dynamic neurons off) / both_off.
No training, no writes, no external mem.write."""
import json, os, sys, math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T

OUT = os.path.join(HERE, "native_r2_exams_controls_results.json")
CKPT = os.path.join(HERE, "ckpt_other_media", "seed20261221_trained.pt")
CHUNK = 64


def gen_bits_mode(m, prompt, target_n=1024, mem_on=True, dyn_on=True):
    saved = m.field_ids.detach().clone()
    saved_active = m.dyn_active.detach().clone()
    m.eval()
    if not dyn_on:
        with torch.no_grad(): m.dyn_active.zero_()
    # full: keep prior field + prompt; memoff: ignore prior field, prompt only
    base = saved if mem_on else torch.zeros(0, dtype=torch.long)
    with torch.no_grad(): m.field_ids = torch.cat([base, torch.tensor(prompt, dtype=torch.long)], 0)
    out = []
    with torch.no_grad():
        for _ in range(target_n):
            lg = m._op(m._ctx())[-1]
            nxt = int(torch.argmax(lg[[0, 1]]).item())
            out.append(nxt)
            m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
    with torch.no_grad(): m.field_ids = saved; m.dyn_active = saved_active
    return out


def gen_text_mode(m, prompt, max_new=24, mem_on=True, dyn_on=True):
    saved = m.field_ids.detach().clone(); saved_active = m.dyn_active.detach().clone()
    m.eval()
    if not dyn_on:
        with torch.no_grad(): m.dyn_active.zero_()
    base = saved if mem_on else torch.zeros(0, dtype=torch.long)
    with torch.no_grad(): m.field_ids = torch.cat([base, torch.tensor(prompt, dtype=torch.long)], 0)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            lg = m._op(m._ctx())[-1]
            nxt = int(torch.argmax(lg[:256]).item()); out.append(nxt)
            m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
            if nxt == 0: break
    with torch.no_grad(): m.field_ids = saved; m.dyn_active = saved_active
    return out


def text_ce(m, mem_on, dyn_on):
    saved = m.field_ids.detach().clone(); saved_active = m.dyn_active.detach().clone()
    m.eval()
    if not dyn_on:
        with torch.no_grad(): m.dyn_active.zero_()
    tag_t, fn_t = N.MOD["text"]; cards = json.load(open(os.path.join(N.V12, fn_t), encoding="utf-8")).get("cards", [])
    ce = []
    with torch.no_grad():
        for c in cards:
            if c.get("split") != "dev": continue
            toks = list(c.get("text", "").encode("utf-8"))[:128]
            if not toks: continue
            m.field_ids = saved.clone() if mem_on else torch.zeros(0, dtype=torch.long)
            lg, tg = m.eval_chunk(torch.tensor([tag_t] + toks + [N.EOS], dtype=torch.long)[:CHUNK], mem_on=mem_on)
            ce.append(float(F.cross_entropy(lg, tg)))
    with torch.no_grad(): m.field_ids = saved; m.dyn_active = saved_active
    return round(sum(ce) / max(1, len(ce)), 4)


def run_mode(m, modes, mem_on, dyn_on):
    cat_t = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sun_t = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    cat_p = E.gen_bits_mode if False else None
    cat_pred = gen_bits_mode(m, [N.TAG_TEXT] + list("画猫".encode("utf-8")), 1024, mem_on, dyn_on)
    sun_pred = gen_bits_mode(m, [N.TAG_TEXT] + list("这是太阳".encode("utf-8")), 1024, mem_on, dyn_on)
    mm = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        items = [c for c in cards if c.get("split") == "dev"]
        ex = 0; samples = []
        for c in items:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            ids = gen_text_mode(m, [tag] + toks + [N.EOS, N.TAG_TEXT], 24, mem_on, dyn_on)
            got = bytes([x for x in ids if 0 <= x < 256]).decode("utf-8", errors="ignore").strip("\x00 ")
            want = str(c.get("title", ""))
            if got == want: ex += 1
            if len(samples) < 2: samples.append({"want": want, "got": got})
        mm[mod] = {"n": len(items), "exact": round(ex / max(1, len(items)), 4), "samples": samples}
    mm["mean_exact"] = round(sum(mm[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
    return {"cat": E.bits_metrics(cat_pred, cat_t), "feeling_sun": E.bits_metrics(sun_pred, sun_t),
            "multimodal": mm, "text_dev_ce": text_ce(m, mem_on, dyn_on)}


def main():
    torch.manual_seed(20261221)
    m, ck = T.load_dyn(CKPT)
    print("loaded", CKPT, "active", int(m.dyn_active.sum()), "field", int(m.field_ids.numel()), flush=True)
    res = {"note": "R2 three exams on same current NativeFieldDyn checkpoint + 4 inference controls (full/memoff/dynoff/both_off); no training",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()), "field_tokens_at_load": int(m.field_ids.numel()),
           "controls": {}}
    for name, mem_on, dyn_on in [("full", True, True), ("memoff", False, True), ("dynoff", True, False), ("both_off", False, False)]:
        r = run_mode(m, name, mem_on, dyn_on)
        res["controls"][name] = r
        print(name, "cat", r["cat"], "sun", r["feeling_sun"], "mm", r["multimodal"]["mean_exact"], "textCE", r["text_dev_ce"], flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
