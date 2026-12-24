# -*- coding: utf-8 -*-
"""扩展教材 v8：只替换音乐 token —— 24 band 时间平均 + 24 band 时间标准差（48 tokens，8 档），
试图区分 narr/inst、sax/sax-v2；图像/视频/文本沿用 v5；probe 卡音乐重建；不改冻结题集/留出。"""
import json, os, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BASE = os.path.dirname(ROOT)
V5 = os.path.join(ROOT, "教材", "扩展", "v5"); EXT = os.path.join(ROOT, "教材", "扩展", "v8")
FF = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"
sys.path.insert(0, HERE)


def audio_mstd(path, start=5.0, dur=8.0, bins=24):
    raw = subprocess.check_output([FF, "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                                   "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=60)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < 4096: x = np.pad(x, (0, 4096 - len(x)))
    frames = []
    for i in range(0, max(1, len(x) - 2048), 2048):
        fr = x[i:i + 4096]
        if len(fr) < 4096: fr = np.pad(fr, (0, 4096 - len(fr)))
        spec = np.abs(np.fft.rfft(fr)); edges = np.linspace(0, len(spec), bins + 1).astype(int)
        frames.append([float(np.mean(spec[a:max(a + 1, b)])) for a, b in zip(edges[:-1], edges[1:])])
    arr = np.array(frames, dtype=np.float32) + 1e-8
    mean = np.log1p(arr.mean(0) * 50.0); std = np.log1p(arr.std(0) * 50.0)
    mean = mean / max(1e-8, float(mean.max())); std = std / max(1e-8, float(std.max()))
    return [min(7, int(float(v) * 8.0)) for v in mean] + [min(7, int(float(v) * 8.0)) for v in std]


def main():
    os.makedirs(EXT, exist_ok=True)
    music = []
    for c in json.load(open(os.path.join(V5, "music_cards.json"), encoding="utf-8"))["cards"]:
        if not os.path.exists(c["source"]): continue
        d = dict(c); d["tokens"] = audio_mstd(c["source"], c.get("segment_start_s", 5.0), 8.0)
        music.append(d)
    json.dump({"note": "music v8: 24-band time mean + std, 8-level, 48 tokens; same tracks/segments as v5", "cards": music},
              open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    probes = json.load(open(os.path.join(V5, "probe_cards.json"), encoding="utf-8"))["cards"]
    newp = []
    for p in probes:
        q = dict(p)
        if p["modality"] == "music":
            q["tokens"] = audio_mstd(p["source"], p.get("segment_start_s", 5.0), 8.0)
        newp.append(q)
    json.dump({"note": "probe cards v8: music re-tokenized mean/std; image/video from v5", "counts": {"music": sum(1 for p in newp if p["modality"] == "music"),
               "image": sum(1 for p in newp if p["modality"] == "image"), "video": sum(1 for p in newp if p["modality"] == "video")}, "cards": newp},
              open(os.path.join(EXT, "probe_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for n in ("image_cards.json", "video_cards.json", "text_cards.json"):
        shutil.copyfile(os.path.join(V5, n), os.path.join(EXT, n))

    # 诊断：probe 音乐 token 与 train 音乐最邻近标签
    tr = [c for c in music if c["split"] == "train"]; same = 0; nprobe = 0
    for p in newp:
        if p["modality"] != "music": continue
        nprobe += 1
        best = min(tr, key=lambda c: sum(x != y for x, y in zip(p["tokens"], c["tokens"])))
        if best["title"] == p["title"]: same += 1
    cat = {"note": "扩展教材 v8：音乐 mean+std 48 tokens；toy；dev/probe 同源非独立泛化",
           "counts": {"music": len(music), "image": 38, "video": 24, "text": 300},
           "music_unique_tokens": len({tuple(c["tokens"]) for c in music}),
           "music_probe_nearest_same": round(same / max(1, nprobe), 3), "music_probe_n": nprobe,
           "music_zero": sum(all(t == 0 for t in c["tokens"]) for c in music)}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
