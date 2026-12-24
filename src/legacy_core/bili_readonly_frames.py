# -*- coding: utf-8 -*-
"""bili_readonly_frames.py: READ-ONLY watch public Bilibili videos: fetch public 360p stream via GET,
decode 4 keyframes with PyAV, save PNGs and image tokens. No login/cookies, no POST, no comment actions."""
import json, os, sys, time, urllib.request
import numpy as np
from PIL import Image
import av

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "bili_readonly_corpus_20261221.jsonl")
VID_DIR = os.path.join(HERE, "bili_videos"); FRAME_DIR = os.path.join(HERE, "bili_frames")
OUT = os.path.join(HERE, "bili_video_frames_20261221.json")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"
HDR = {"User-Agent": UA, "Referer": "https://www.bilibili.com/"}


def get_json(u):
    req = urllib.request.Request(u, headers=HDR)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def image_tokens(path):
    a = np.asarray(Image.open(path).convert("L").resize((24, 24)), dtype=np.float32) / 255.0
    p = a.reshape(4, 6, 4, 6); toks = []
    for r in range(4):
        for c in range(4):
            q = p[r, :, c, :]; rs = float(np.std(q.mean(1))); cs = float(np.std(q.mean(0)))
            o = 3 if (rs > .05 and cs > .05) else 1 if (rs > cs and rs > .05) else 2 if (cs > rs and cs > .05) else 0
            toks.append(int(np.clip(round(float(q.mean()) * 15), 0, 15)) * 4 + o)
    return toks


def main():
    os.makedirs(VID_DIR, exist_ok=True); os.makedirs(FRAME_DIR, exist_ok=True)
    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]
    # shortest two with cid
    rows = sorted([r for r in rows if r.get("cid") and r.get("duration")], key=lambda r: r["duration"])[:2]
    out = []
    for row in rows:
        bv, cid, dur = row["bvid"], row["cid"], int(row["duration"])
        rec = {"bvid": bv, "title": row.get("title"), "url": row.get("url"), "frames": [], "frame_tokens": []}
        try:
            j = get_json("https://api.bilibili.com/x/player/playurl?bvid=%s&cid=%s&qn=16&fnval=1" % (bv, cid))
            d = ((j.get("data") or {}).get("durl") or [{}])[0]
            video_url = d.get("url")
            if not video_url: raise RuntimeError("no durl: %s" % j.get("message"))
            mp4 = os.path.join(VID_DIR, bv + "_360.mp4")
            req = urllib.request.Request(video_url, headers={**HDR, "Referer": "https://www.bilibili.com/video/" + bv})
            with urllib.request.urlopen(req, timeout=60) as r, open(mp4, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk: break
                    f.write(chunk)
            rec["mp4"] = mp4
            # decode at 15/40/65/85%
            for i, frac in enumerate((0.15, 0.40, 0.65, 0.85), 1):
                target = max(1.0, dur * frac)
                c = av.open(mp4); c.seek(int(target * av.time_base), any_frame=False, backward=True)
                frame = None
                for fr in c.decode(video=0):
                    frame = fr.to_image(); break
                c.close()
                if frame is None: continue
                pth = os.path.join(FRAME_DIR, "%s_f%d.png" % (bv, i))
                frame.save(pth)
                rec["frames"].append({"t_s": round(target, 1), "path": pth, "tokens": image_tokens(pth)})
            rec["ok"] = True
        except Exception as e:
            rec["ok"] = False; rec["error"] = repr(e)
        out.append(rec)
        print(bv, "ok" if rec.get("ok") else rec.get("error"), "frames", len(rec["frames"]), flush=True)
        time.sleep(0.5)
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
