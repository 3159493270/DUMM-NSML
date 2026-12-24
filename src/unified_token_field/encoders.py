# -*- coding: utf-8 -*-
"""Native raw-signal encoders for unified field v0.

No captions / no text descriptions for image/audio/video/graphic. Each encoder
returns native tokens (modality, kind, code) from raw pixels/waveform/frames/
vector commands/symbols. Prototype codebooks are hand quantizers, not trained.
"""
import numpy as np

# math expression symbols: codes 0..29; digits map to themselves.
MATH = {"+": 10, "-": 11, "*": 12, "/": 13, "=": 14, "(": 15, ")": 16, ".": 17,
        "^": 18, "x": 19, "y": 20, "<": 21, ">": 22, "sqrt": 23, "sum": 24,
        "int": 25, "lim": 26, "pi": 27, "e": 28, "i": 29}
# graphic command codes 0..15; coordinate codes 32..63 (x), 64..95 (y)
GRAPHIC_CMD = {"M": 0, "L": 1, "C": 2, "Z": 3, "FILL": 4, "STROKE": 5, "TRANSFORM": 6}


def encode_text(text: str):
    """UTF-8 bytes as native text tokens; no external tokenizer."""
    return [("text", "byte", b) for b in text.encode("utf-8")]


def encode_math(expr: str):
    out = []
    for ch in expr:
        if ch.isdigit():
            out.append(("math", "numeral", int(ch)))
        elif ch == " ":
            out.append(("math", "space", 30))
        elif ch in MATH:
            out.append(("math", "operator", MATH[ch]))
        else:
            # unknown symbol token; kept as native code, not silently dropped
            out.append(("math", "unknown", (ord(ch) % 200) + 31))
    return out


def _patch4(img):
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    h, w = a.shape
    out = []
    for y in range(0, h - 3, 4):
        for x in range(0, w - 3, 4):
            p = a[y:y + 4, x:x + 4]
            luma = 0 if p.mean() < .25 else 1 if p.mean() < .5 else 2 if p.mean() < .75 else 3
            gx = float(np.abs(np.diff(p, axis=1)).mean())
            gy = float(np.abs(np.diff(p, axis=0)).mean())
            # 0 flat / 1 mostly vertical edge / 2 mostly horizontal / 3 mixed
            orient = 0 if max(gx, gy) < .04 else (1 if gx > gy * 1.5 else 2 if gy > gx * 1.5 else 3)
            out.append(("image", "patch", luma * 4 + orient))
    return out


def encode_image(img):
    return _patch4(img)


def encode_graphic(commands):
    """commands: [("M", x, y), ("L", x, y), ("C", x1,y1,x2,y2), ("Z",), ("FILL", r,g,b)].
    Coordinates are quantized to 0..15 and emitted as native command/coord tokens."""
    out = []
    for c in commands:
        op = c[0]
        out.append(("graphic", "cmd", GRAPHIC_CMD.get(op, 15)))
        vals = [int(max(0, min(15, round(float(v))))) for v in c[1:]]
        if op in ("M", "L"):
            for i, q in enumerate(vals[:2]):
                out.append(("graphic", "coord_x" if i % 2 == 0 else "coord_y",
                            32 + q if i % 2 == 0 else 64 + q))
        elif op == "C":
            for i, q in enumerate(vals[:4]):
                out.append(("graphic", "coord_x" if i % 2 == 0 else "coord_y",
                            32 + q if i % 2 == 0 else 64 + q))
        elif op == "FILL":
            for q in vals[:3]:
                out.append(("graphic", "color", 96 + q))
        elif op == "TRANSFORM":
            for q in vals[:4]:
                out.append(("graphic", "transform", 32 + q))
        # Z has no args
    return out


def encode_audio(wave, sr=8000, frame_ms=10):
    """Raw waveform -> frame energy (2 bits) + zero-crossing (2 bits). No text."""
    w = np.asarray(wave, dtype=np.float32)
    if w.ndim > 1:
        w = w.mean(axis=0)
    w = w - w.mean()
    rms = float(np.sqrt((w ** 2).mean()) + 1e-9)
    n = max(1, int(sr * frame_ms / 1000))
    out = []
    for y in range(0, len(w) - n + 1, n):
        f = w[y:y + n]
        e = float(np.sqrt((f ** 2).mean())) / rms
        energy = 0 if e < .35 else 1 if e < .7 else 2 if e < 1.05 else 3
        z = float(np.mean(f[:-1] * f[1:] < 0))
        zcr = 0 if z < .12 else 1 if z < .25 else 2 if z < .38 else 3
        out.append(("audio", "frame", energy * 4 + zcr))
    return out


def encode_video(frames):
    """Sequence of raw frames -> frame-patch native tokens + motion tokens."""
    out = []
    prev = None
    for fi, fr in enumerate(frames):
        a = np.asarray(fr, dtype=np.float32)
        if a.ndim == 3:
            a = a.mean(axis=2)
        out.extend(("video", "frame_patch", code) for _, _, code in _patch4(a))
        if prev is not None:
            d = float(np.abs(a - prev).mean())
            m = 0 if d < .03 else 1 if d < .10 else 2 if d < .25 else 3
            out.append(("video", "motion", m))
        prev = a
    return out
