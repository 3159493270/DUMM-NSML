# -*- coding: utf-8 -*-
"""扩展教材 v13：音乐改为 8x8 时频 log-power 图案 token（64 个，8 级），
试图让 narr/inst 的时频纹理可分；v10 的图/视频/文本不变；probe/fresh 音乐同步换。"""
import json, os, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); V10 = os.path.join(ROOT, "教材", "扩展", "v10"); EXT = os.path.join(ROOT, "教材", "扩展", "v13")
FF = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"


def raw_spec(path, start, dur=30.0, sr=16000, nfft=2048, hop=512, tbins=8, fbins=8):
    raw = subprocess.check_output([FF, "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                                   "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"], timeout=60)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < nfft: x = np.pad(x, (0, nfft - len(x)))
    frames = []
    for i in range(0, max(1, len(x) - nfft + 1), hop):
        fr = x[i:i + nfft]
        if len(fr) < nfft: fr = np.pad(fr, (0, nfft - len(fr)))
        spec = np.abs(np.fft.rfft(fr * np.hanning(nfft))) + 1e-8
        frames.append(np.log1p(spec ** 2 * 1000.0))
    arr = np.stack(frames, 0)  # T x F
    edges = np.unique(np.geomspace(1, arr.shape[1], fbins + 1).astype(int))
    if len(edges) < fbins + 1: edges = np.linspace(0, arr.shape[1], fbins + 1).astype(int)
    # time chunks
    tidx = np.linspace(0, arr.shape[0], tbins + 1).astype(int)
    out = np.zeros((tbins, fbins), dtype=np.float32)
    for ti in range(tbins):
        seg = arr[tidx[ti]:max(tidx[ti] + 1, tidx[ti + 1])].mean(0)
        for fi in range(fbins):
            out[ti, fi] = seg[edges[fi]:max(edges[fi] + 1, edges[fi + 1])].mean()
    return out.reshape(-1)


def main():
    os.makedirs(EXT, exist_ok=True)
    music = json.load(open(os.path.join(V10, "music_cards.json"), encoding="utf-8"))["cards"]
    probes = json.load(open(os.path.join(V10, "probe_cards.json"), encoding="utf-8"))["cards"]
    fresh = json.load(open(os.path.join(V10, "probe_cards_v2.json"), encoding="utf-8"))["cards"]
    raw = []
    for c in music: raw.append(raw_spec(c["source"], c.get("segment_start_s", 5.0), 30.0))
    for c in probes:
        if c["modality"] == "music": raw.append(raw_spec(c["source"], c.get("segment_start_s", 5.0), 30.0))
    for c in fresh:
        if c["modality"] == "music": raw.append(raw_spec(c["source"], c.get("segment_start_s", 5.0), 30.0))
    allv = np.concatenate(raw)
    lo, hi = np.percentile(allv, 5), np.percentile(allv, 95)
    def tok(v): return [min(7, max(0, int((float(x) - lo) / max(1e-8, hi - lo) * 8.0))) for x in v]
    it = iter(raw)
    newm = []
    for c in music:
        d = dict(c); d["tokens"] = tok(next(it)); newm.append(d)
    json.dump({"note": "music v13: 8x8 log-power time-frequency pattern token (64, 8-level); v10 cards/splits", "cards": newm},
              open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    def rebuild(cards, name):
        out = []
        for c in cards:
            d = dict(c)
            if c["modality"] == "music": d["tokens"] = tok(next(it))
            out.append(d)
        json.dump({"note": name, "cards": out}, open(os.path.join(EXT, name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rebuild(probes, "probe_cards.json"); rebuild(fresh, "probe_cards_v2.json")
    for n in ("image_cards.json", "video_cards.json", "text_cards.json"):
        shutil.copyfile(os.path.join(V10, n), os.path.join(EXT, n))
    json.dump({"note": "扩展教材 v13：音乐 8x8 时频图案 64-token；同源，非独立泛化",
               "counts": {"music": len(newm), "image": 38, "video": 24, "text": 300},
               "music_unique_tokens": len({tuple(c["tokens"]) for c in newm})},
              open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"n": len(newm), "unique": len({tuple(c["tokens"]) for c in newm})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
