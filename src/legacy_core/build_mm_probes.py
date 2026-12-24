# -*- coding: utf-8 -*-
"""构建 L1MM 多模态 probe 题库：音乐/视频新时间段 + 线稿 rot270；不碰 v4 train/dev，不碰冻结留出 18。"""
import json, os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from build_expanded_curriculum_v4 import audio_tokens8, video_spatial8

V4 = os.path.join(ROOT, "教材", "扩展", "v4")
OUT = os.path.join(V4, "probe_cards.json")


def img_tokens(im):
    im = im.convert("L").resize((8, 8))
    return [min(3, int(float(x) * 4.0)) for x in np.asarray(im, dtype=np.float32).reshape(-1) / 255.0]


def main():
    music = json.load(open(os.path.join(V4, "music_cards.json"), encoding="utf-8"))["cards"]
    video = json.load(open(os.path.join(V4, "video_cards.json"), encoding="utf-8"))["cards"]
    image = json.load(open(os.path.join(V4, "image_cards.json"), encoding="utf-8"))["cards"]
    probes = []
    # 每首曲取两个新时间段（245s/275s，未在 train/dev 中）
    seen_tracks = sorted({(c["source"], c["title"]) for c in music})
    for i, (src, title) in enumerate(seen_tracks):
        for j, st in enumerate((245.0, 275.0)):
            probes.append({"id": f"probe-mus-{i}-{j}", "modality": "music", "title": title, "source": src,
                           "segment_start_s": st, "tokens": audio_tokens8(src, st, 8.0), "split": "probe"})
    # 每个视频取新时间段（15s/20s）
    seen_vids = sorted({(c["source"], c["title"]) for c in video})
    for i, (src, title) in enumerate(seen_vids):
        for j, st in enumerate((15.0, 20.0)):
            probes.append({"id": f"probe-vid-{i}-{j}", "modality": "video", "title": title, "source": src,
                           "segment_start_s": st, "frames": 4, "tokens": video_spatial8(src, st, 4, 4), "split": "probe"})
    # 每张线稿取 rot270（train=orig/flip, dev=rot90/rot180）
    seen_sk = sorted({(c["source"], c["title"]) for c in image if c.get("kind", "").startswith("sketch")})
    for i, (src, title) in enumerate(seen_sk):
        im = Image.open(src).transpose(Image.ROTATE_270)
        probes.append({"id": f"probe-img-{i}", "modality": "image", "title": title, "source": src,
                       "kind": "sketch_rot270", "tokens": img_tokens(im), "split": "probe"})
    out = {"note": "L1MM probe cards: new time segments (music/video) + rot270 sketches; for dynamic correction, NOT final test; same-source caveat",
           "counts": {"music": sum(1 for p in probes if p["modality"] == "music"), "image": sum(1 for p in probes if p["modality"] == "image"),
                      "video": sum(1 for p in probes if p["modality"] == "video")}, "cards": probes}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"counts": out["counts"], "unique_tokens": {"music": len({tuple(p["tokens"]) for p in probes if p["modality"] == "music"}),
          "image": len({tuple(p["tokens"]) for p in probes if p["modality"] == "image"}),
          "video": len({tuple(p["tokens"]) for p in probes if p["modality"] == "video"})}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
