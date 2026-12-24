# -*- coding: utf-8 -*-
"""诊断 L1MM v7 probe 失败：probe token 与 v4 train token 的最邻近标签是否已混。"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); V4 = os.path.join(ROOT, "教材", "扩展", "v4")


def load(n): return json.load(open(os.path.join(V4, n), encoding="utf-8"))["cards"]


def dist(a, b):
    if len(a) != len(b): return 1e9
    return sum(x != y for x, y in zip(a, b))


def main():
    train = {m: [c for c in load({"music": "music_cards.json", "image": "image_cards.json", "video": "video_cards.json"}[m]) if c["split"] == "train"] for m in ("music", "image", "video")}
    probes = json.load(open(os.path.join(V4, "probe_cards.json"), encoding="utf-8"))["cards"]
    out = {}
    for m in ("music", "image", "video"):
        rows = []
        for p in probes:
            if p["modality"] != m: continue
            best = min(train[m], key=lambda c: dist(p["tokens"], c["tokens"]))
            d = dist(p["tokens"], best["tokens"])
            rows.append({"probe": p["id"], "want": p["title"], "nearest": best["title"], "hamming": d,
                         "same": best["title"] == p["title"]})
        out[m] = {"n": len(rows), "nearest_same": round(sum(r["same"] for r in rows) / len(rows), 3), "rows": rows}
        print(m, out[m]["nearest_same"], flush=True)
        for r in rows:
            if not r["same"]: print("  BAD", r["probe"], r["want"], "-> nearest", r["nearest"], "hamming", r["hamming"], flush=True)
    json.dump({"note": "probe token nearest-train diagnosis (Hamming; same modality); no model involved", "out": out},
              open(os.path.join(HERE, "v7_probe_token_diag.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
