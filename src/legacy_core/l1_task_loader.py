# -*- coding: utf-8 -*-
"""l1_task_loader.py: L1-b data loader/stat only (no training).
Builds [TAG]+tokens+[EOS] sequences from v13 with source-disjoint dev for
image/music/video (per l1_split_manifest.json); text dev is same-source.
"""
import json, os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "教材", "扩展", "v13")
OUT = os.path.join(HERE, "l1_task_stats.json")
TAG = {"image": 256, "music": 257, "video": 258, "text": 259}
EOS = 260


def load(mod):
    return json.load(open(os.path.join(D, mod + "_cards.json"), encoding="utf-8")).get("cards", [])


def toks(c, mod):
    if mod == "text":
        return list(c.get("text", "").encode("utf-8"))
    return [int(t) for t in c.get("tokens", [])]


def main():
    man = json.load(open(os.path.join(HERE, "l1_split_manifest.json"), encoding="utf-8"))
    stats = {"note": "L1-b sequence stats only; no training; V=261 data tokens; candidate L1 V=4096 placeholder mismatch still open; text dev same-source",
             "modalities": {}}
    for mod in ("image", "music", "video", "text"):
        cards = load(mod)
        if mod == "text":
            tr = [c for c in cards if c.get("split") == "train"]
            dv = [c for c in cards if c.get("split") == "dev"]
        else:
            dev_ids = set(man["modalities"][mod]["dev_card_ids"])
            tr = [c for c in cards if c.get("id") not in dev_ids]
            dv = [c for c in cards if c.get("id") in dev_ids]
        def seq(c):
            return [TAG[mod]] + toks(c, mod) + [EOS]
        trs = [seq(c) for c in tr]; dvs = [seq(c) for c in dv]
        stats["modalities"][mod] = {
            "train_cards": len(tr), "dev_cards": len(dv),
            "train_tokens": sum(len(s) for s in trs), "dev_tokens": sum(len(s) for s in dvs),
            "train_len_min_max": [min(map(len, trs)), max(map(len, trs))] if trs else None,
            "dev_len_min_max": [min(map(len, dvs)), max(map(len, dvs))] if dvs else None,
            "token_id_max_train": max((max(s) for s in trs), default=None),
            "same_source_text": mod == "text",
        }
        print(mod, stats["modalities"][mod], flush=True)
    stats["total"] = {k: sum(v[k] for v in stats["modalities"].values()) for k in ("train_cards", "dev_cards", "train_tokens", "dev_tokens")}
    stats["V_data"] = max(v["token_id_max_train"] for v in stats["modalities"].values()) + 1
    open(OUT, "w", encoding="utf-8").write(json.dumps(stats, ensure_ascii=False, indent=1))
    print("TOTAL", stats["total"], "V_data", stats["V_data"], flush=True)


if __name__ == "__main__":
    main()
