# -*- coding: utf-8 -*-
"""扩展多模态教材 v6：在 v5 基础上加 12 条 ACE-Step raw 生成曲（每曲 2 train/1 dev 相对段），
图像/视频/文本/probe 沿用 v5；不碰冻结题集/留出；同曲 dev 非独立泛化。"""
import glob, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BASE = os.path.dirname(ROOT)
V5 = os.path.join(ROOT, "教材", "扩展", "v5"); EXT = os.path.join(ROOT, "教材", "扩展", "v6")
sys.path.insert(0, HERE)
from build_expanded_curriculum_v4 import audio_tokens8

FP = r"G:\Station\tools\ffmpeg\bin\ffprobe.exe"


def duration(p):
    out = subprocess.check_output([FP, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], timeout=30)
    if isinstance(out, bytes): out = out.decode("utf-8", "ignore")
    return float(str(out).strip().splitlines()[0])


def main():
    os.makedirs(EXT, exist_ok=True)
    music = json.load(open(os.path.join(V5, "music_cards.json"), encoding="utf-8"))["cards"]
    raws = sorted(glob.glob(os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "**", "_raw", "**", "*.wav"), recursive=True))
    raws = [p for p in raws if os.path.exists(p)][:12]
    added = 0
    for i, p in enumerate(raws):
        try: dur = duration(p)
        except Exception: continue
        if dur < 20: continue
        tag = os.path.basename(os.path.dirname(os.path.dirname(p))) + "-" + os.path.basename(p)[:8]
        title = "raw-" + tag
        for j, (frac, split) in enumerate(((0.10, "train"), (0.40, "train"), (0.70, "dev"))):
            music.append({"id": f"raw-{i}-{j}", "modality": "music", "title": title, "source": p,
                          "segment_frac": frac, "segment_start_s": round(dur * frac, 2), "dur_s": 8.0,
                          "tokens": audio_tokens8(p, dur * frac, 8.0), "split": split})
        added += 1
    json.dump({"note": "music v6 = v5 + 12 raw ACE-Step tracks (2 train/1 dev relative segments each); same-track dev; not independent",
               "n_original": len(json.load(open(os.path.join(V5, "music_cards.json"), encoding="utf-8"))["cards"]),
               "n_raw_tracks": added, "cards": music},
              open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for n in ("image_cards.json", "video_cards.json", "text_cards.json", "probe_cards.json"):
        src = os.path.join(V5, n); dst = os.path.join(EXT, n)
        if os.path.exists(src): shutil.copyfile(src, dst)
    cat = {"note": "扩展多模态教材 v6：v5 + 12 raw 曲；同源片段/变换非独立泛化；toy；非 AGI/大模型",
           "counts": {"music": len(music), "image": len(json.load(open(os.path.join(EXT, "image_cards.json"), encoding="utf-8"))["cards"]),
                      "video": len(json.load(open(os.path.join(EXT, "video_cards.json"), encoding="utf-8"))["cards"]),
                      "text": len(json.load(open(os.path.join(EXT, "text_cards.json"), encoding="utf-8"))["cards"])},
           "music_tracks": {"original": 6, "raw_added": added},
           "zero_music": sum(all(t == 0 for t in c["tokens"]) for c in music)}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
