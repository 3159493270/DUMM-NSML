# -*- coding: utf-8 -*-
"""Unified token field v0 smoke: raw native inputs from six modalities -> ONE field.
No captions, no 8-token pages, no NSML page table. Random-init model forward/backward
only; this proves the field/protocol runs, NOT capability."""
import json, os, sys, math
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, VOCAB_SIZE, MODALITIES
from encoders import (encode_text, encode_math, encode_image, encode_graphic,
                      encode_audio, encode_video)
from field_model import FieldModel


def raw_inputs():
    # raw image: 12x12 checker/gradient in pixels
    yy, xx = np.mgrid[0:12, 0:12]
    img = (((xx // 4 + yy // 4) % 2) * 0.8 + 0.1 + 0.05 * (xx / 12.0)).astype(np.float32)
    # raw audio: 8000 Hz, 0.12 s, 220 Hz tone with fade
    sr = 8000
    t = np.arange(int(sr * 0.12)) / sr
    wave = (0.6 * np.sin(2 * math.pi * 220 * t) * (1 - 0.5 * t / t[-1])).astype(np.float32)
    # raw video: two 12x12 frames, second shifted by one patch column
    v0 = img
    v1 = np.roll(img, shift=4, axis=1)
    # raw vector graphic commands: square + fill
    graphic = [("M", 2, 2), ("L", 10, 2), ("L", 10, 10), ("L", 2, 10), ("Z",),
               ("FILL", 8, 3, 1)]
    return {
        "text": encode_text("你好，小家伙。"),
        "math": encode_math("1+1=2"),
        "image": encode_image(img),
        "graphic": encode_graphic(graphic),
        "audio": encode_audio(wave, sr=sr),
        "video": encode_video([v0, v1]),
    }


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    fld = UnifiedTokenField()
    raw = raw_inputs()
    for m in raw:
        fld.append_many(raw[m])
    fld.assert_unified()
    field_path = os.path.join(HERE, "demo_field.json")
    fld.save(field_path)
    fld2 = UnifiedTokenField.load(field_path)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok_ids, mod_ids = fld.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = model(tok_ids, mod_ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok_ids[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    res = {
        "prototype": "unified_token_field_v0",
        "status": "protocol/smoke only; NOT trained; NOT capability",
        "single_field": True, "page_table": False, "nsml_pages": False,
        "vocab_size": VOCAB_SIZE, "num_modalities": len(MODALITIES),
        "token_counts": {m: len(raw[m]) for m in raw},
        "total_tokens": len(fld.tokens),
        "summary": fld.summary(),
        "reload_exact": reload_exact,
        "caption_tokens": 0,
        "native_inputs": {"image": "raw 12x12 pixels -> 4x4 patch features",
                           "graphic": "native vector commands/quantized coords",
                           "audio": "raw 8000 Hz waveform -> 10 ms frame energy/ZCR",
                           "video": "raw 12x12 frames -> patch features + motion",
                           "text": "UTF-8 bytes", "math": "native digit/operator symbols"},
        "model": {"name": "FieldModel(1-layer GRU, shared token embedding + modality embedding)",
                  "params": model.param_count(), "d": 48,
                  "forward_ok": bool(torch.isfinite(logits).all()),
                  "random_loss": float(loss.item()), "backward_grads_finite": grads_ok},
        "note": "One flat token field; no per-modality separate model; no 8-token page; not trained; native codebooks/quantizers still hand-made; no release."
    }
    open(os.path.join(HERE, "demo_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "summary"}, ensure_ascii=False))
    if not (reload_exact and grads_ok and res["model"]["forward_ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
