# -*- coding: utf-8 -*-
"""L1 片段互动物理样件 v0 backend (EXPERIMENTAL).
One v10 standalone student; 7 fragment heads; NOT the unified-field backbone;
NOT full L1. Local demo only; no release."""
import base64, io, json, os, sys, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn.functional import softmax

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from atom_l1_unified_student import L1UnifiedStudent
from atom_l1_math_operators_v2 import render as op_render, SYMBOLS as OPS
from atom_l1_language_graphemes import render as lang_render
from atom_l1_graphic_primitives import render as graphic_render, CLASSES as GRAPHICS

FONT_DIR = r"C:\Windows\Fonts"
CHARS = ["的", "了", "你", "我", "在", "是", "不", "人", "天", "地", "日", "月", "山", "水", "风", "花", "雪", "诗", "词", "文"]
INITIALS = ["b", "c", "d", "f", "h", "l", "n", "r", "sh", "t", "w", "x", "y", "z"]
FINALS = ["ai", "an", "e", "en", "eng", "i", "ian", "o", "u", "ua", "ue", "ui"]
TONES = [1, 2, 3, 4, 5]
MODES = ("digit", "operator", "language", "graphic")
ATOM_MAP = json.load(open(os.path.join(HERE, "atom_map.json"), encoding="utf-8"))


def _atom(kind, label):
    return ATOM_MAP.get(kind, {}).get(str(label))

_model = None


def load_model():
    global _model
    if _model is None:
        m = L1UnifiedStudent()
        state = torch.load(os.path.join(HERE, "weights", "atom_l1_unified_student_v10_seed20262871.pt"), map_location="cpu")
        m.load_state_dict(state)
        m.eval()
        _model = m
    return _model


def _crop_ink(img):
    a = np.asarray(img.convert("L"))
    mask = a < 200
    if int(mask.sum()) < 5:
        raise ValueError("no ink found")
    ys, xs = np.where(mask)
    return img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def _to_tensor(arr):
    a = np.asarray(arr, dtype=np.float32) / 255.0
    return torch.tensor(a, dtype=torch.float32)[None, None, :, :]


def _prep(img, mode):
    img = img.convert("L")
    if mode == "language":
        return _to_tensor(img.resize((32, 32)))
    if mode == "digit":
        if img.size == (8, 8):
            return _to_tensor(img.resize((32, 32), Image.BILINEAR))
        c = _crop_ink(img)
        c = c.resize((8, 8), Image.BILINEAR).resize((32, 32), Image.BILINEAR)
        return _to_tensor(c)
    # operator / graphic: trim and center in 24x24 on white 32x32
    c = _crop_ink(img)
    c.thumbnail((24, 24), Image.BILINEAR)
    canvas = Image.new("L", (32, 32), 255)
    canvas.paste(c, ((32 - c.width) // 2, (32 - c.height) // 2))
    return _to_tensor(canvas)


def _top3(logits, labels):
    p = softmax(torch.tensor(logits), dim=-1)
    vals, idx = torch.topk(p, k=min(3, len(labels)))
    return [{"label": labels[int(i)], "p": round(float(v), 4)} for v, i in zip(vals, idx)]


def predict(payload):
    mode = str(payload.get("mode", "")).strip()
    if mode not in MODES:
        raise ValueError("unknown mode")
    preset = payload.get("preset")
    text = str(payload.get("text", "")).strip()
    img_b64 = payload.get("image")
    model = load_model()
    if mode == "language":
        if text not in CHARS:
            raise ValueError("当前只覆盖 20 个字形种子：" + "".join(CHARS))
        rng = np.random.default_rng(1)
        img = Image.fromarray((lang_render("deng.ttf", text, rng) * 255).astype("uint8"))
        x = _to_tensor(np.asarray(img, dtype=np.float32))  # already 32x32
    else:
        if preset is not None:
            if mode == "digit":
                if str(preset) not in [str(i) for i in range(10)]:
                    raise ValueError("digit preset 0..9")
                img = Image.open(os.path.join(HERE, "samples", "digit_%s.png" % preset))
            elif mode == "operator":
                if preset not in OPS:
                    raise ValueError("operator preset")
                rng = np.random.default_rng(1)
                img = Image.fromarray((op_render("consola.ttf", preset, rng) * 255).astype("uint8"))
            else:
                if preset not in GRAPHICS:
                    raise ValueError("graphic preset")
                rng = np.random.default_rng(1)
                img = Image.fromarray((graphic_render(preset, rng) * 255).astype("uint8"))
        elif img_b64:
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            img = Image.open(io.BytesIO(base64.b64decode(img_b64)))
        else:
            raise ValueError("no image")
        x = _prep(img, mode)

    with torch.no_grad():
        z = model(x)
    if mode == "digit":
        lab = [str(i) for i in range(10)]; logits = z[0][0]; label = lab[int(logits.argmax())]
        return {"mode": mode, "head": "digit", "label": label, "atom": _atom("digit", label),
                "confidence": round(float(softmax(logits, dim=-1).max()), 4), "top3": _top3(logits, lab)}
    if mode == "operator":
        logits = z[1][0]; label = OPS[int(logits.argmax())]
        return {"mode": mode, "head": "operator", "label": label, "atom": _atom("operator", label),
                "confidence": round(float(softmax(logits, dim=-1).max()), 4), "top3": _top3(logits, OPS)}
    if mode == "graphic":
        logits = z[6][0]; label = GRAPHICS[int(logits.argmax())]
        return {"mode": mode, "head": "graphic", "label": label, "atom": _atom("graphic", label),
                "confidence": round(float(softmax(logits, dim=-1).max()), 4), "top3": _top3(logits, GRAPHICS)}
    # language: 4 heads
    out = {}
    for key, h, labels in (("grapheme", 2, CHARS), ("initial", 3, INITIALS), ("final", 4, FINALS), ("tone", 5, [str(t) for t in TONES])):
        logits = z[h][0]; label = labels[int(logits.argmax())]
        out[key] = {"label": label, "atom": _atom(key, label), "confidence": round(float(softmax(logits, dim=-1).max()), 4),
                    "top3": _top3(logits, labels)}
    return {"mode": mode, "text": text, "heads": out}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj, ctype="application/json; charset=utf-8"):
        if isinstance(obj, (dict, list)):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        else:
            body = obj
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            p = os.path.join(HERE, "index.html")
            return self._send(200, open(p, "rb").read(), "text/html; charset=utf-8")
        if self.path == "/api/health":
            return self._send(200, {"ok": True, "mode": "l1_fragment_demo_v0", "experimental": True})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            payload = json.loads(raw.decode("utf-8"))
            res = predict(payload)
            res["experimental"] = True
            res["note"] = "L1 片段互动物理样件 v0；不是统一场主干，不是完整小家伙，不是发布版。"
            return self._send(200, res)
        except Exception as e:
            return self._send(400, {"error": str(e), "trace": traceback.format_exc(limit=2)})


def main():
    torch.set_num_threads(2)
    load_model()
    port = int(os.environ.get("PORT", "8791"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("L1 fragment demo on http://127.0.0.1:%d/" % port, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
