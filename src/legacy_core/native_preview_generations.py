# -*- coding: utf-8 -*-
"""native_preview_generations.py: render what the current NSML·modal candidate can actually
output: segmented cat/sun bits -> PNG, text continuation, open multimodal labels, field recall.
Read-only; no comment writes."""
import json, os, sys
import numpy as np
from PIL import Image
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2f_segment_pos as F2
import native_r2q_stop_head as Q
import native_r0c_field_backbone as C
import native_r2g_multimodal_label as G

OUTDIR = os.path.join(HERE, "NSML模态-生成产物-20261221")
os.makedirs(OUTDIR, exist_ok=True)
CKPT = os.path.join(HERE, "ckpt_r0j_3seed", "seed20261221.pt")
OUT = os.path.join(OUTDIR, "preview_results.json")


def save_bits(bits, path, scale=8):
    a = ((1 - np.asarray(bits, dtype=np.int64).reshape(32, 32)) * 255).astype(np.uint8)
    im = Image.fromarray(a, mode="L").resize((32 * scale, 32 * scale), Image.NEAREST)
    im.save(path)


def main():
    torch.manual_seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    c_pos = [x[2] for x in c_items]; c_lens = [len(x[0]) - x[1] for x in c_items]
    s_pos = [x[2] for x in s_items]; s_lens = [len(x[0]) - x[1] for x in s_items]
    cpred = F2.gen_segments(m, cp, c_pos, c_lens)[:len(cb)]
    spred = F2.gen_segments(m, sp, s_pos, s_lens)[:len(sb)]
    cat = E.bits_metrics(cpred, cb); sun = E.bits_metrics(spred, sb)
    save_bits(cb, os.path.join(OUTDIR, "cat_target.png")); save_bits(cpred, os.path.join(OUTDIR, "cat_generated.png"))
    save_bits(sb, os.path.join(OUTDIR, "sun_target.png")); save_bits(spred, os.path.join(OUTDIR, "sun_generated.png"))
    # 2x2 contact sheet: row1 cat target/generated, row2 sun target/generated
    ims = [Image.open(os.path.join(OUTDIR, p)).convert("L") for p in
           ("cat_target.png", "cat_generated.png", "sun_target.png", "sun_generated.png")]
    sheet = Image.new("L", (512 + 20, 512 + 20), 255)
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 2) * 272, (i // 2) * 272))
    sheet.save(os.path.join(OUTDIR, "cat_sun_contact_sheet.png"))

    # text continuation from prompts (same vehicle, text memoff)
    texts = {}
    for prompt in ("从前", "小暴君", "妈妈说"):
        ids = [N.TAG_TEXT] + list(prompt.encode("utf-8"))
        m.field_ids = torch.zeros(0, dtype=torch.long)
        out_ids = E.gen_text(m, ids, max_new=60)
        texts[prompt] = bytes([x for x in out_ids if 0 <= x < 256]).decode("utf-8", errors="ignore").strip("\x00 ")

    # multimodal open labels with stop head, threshold .3 (best from R2q)
    mm = {}
    mm_m, _ = T.load_dyn(Q.CKPT); mm_m.eval()
    head = Q.train_stop_head(mm_m, G.load_items("train"))
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        dev = [c for c in cards if c.get("split") == "dev"]
        samples = []
        for c in dev[:4]:
            want = str(c.get("title", "")); toks = [int(t) & 255 for t in c.get("tokens", [])]
            tok_len = max(0, 64 - 4 - len(list(want.encode("utf-8"))))
            prompt = [tag] + (toks[-tok_len:] if tok_len else []) + [N.EOS, N.TAG_TEXT]
            got = Q.gen_stop(mm_m, head, prompt, 48, 0.3)
            samples.append({"want": want, "got": got})
        mm[mod] = samples

    # field recall preview: write a value, read it; compare memoff
    fields = []
    for v in (10, 17, 25):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        with torch.no_grad():
            p_full = int(C.VALS[int(C.logits_full(m, v).argmax())])
            p_off = int(C.VALS[int(C.logits_off(m).argmax())])
        fields.append({"written": v, "full_pred": p_full, "memoff_pred": p_off,
                       "full_ok": p_full == v, "memoff_ok": p_off == v})

    res = {"note": "generation previews of R0j seed20261221; segmented bits are adapter outputs, not free generation; no comments posted",
           "checkpoint": CKPT, "active": int(m.dyn_active.sum()), "cat": cat, "sun": sun,
           "contact_sheet": os.path.join(OUTDIR, "cat_sun_contact_sheet.png"),
           "text_samples": texts, "multimodal_open_samples_thr0.3": mm,
           "field_recall_samples": fields, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
