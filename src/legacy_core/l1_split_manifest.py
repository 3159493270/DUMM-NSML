# -*- coding: utf-8 -*-
"""l1_split_manifest.py: build a source-disjoint L1 candidate split from v13 cards.
No training; no edits to source data; text is one source and is marked same-source.
"""
import json, os, hashlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "教材", "扩展", "v13")
OUT = os.path.join(HERE, "l1_split_manifest.json")


def load(mod):
    return json.load(open(os.path.join(D, mod + "_cards.json"), encoding="utf-8")).get("cards", [])


def src(c):
    return c.get("source") or c.get("title") or "?"


def toklen(c):
    if c.get("tokens") is not None: return len(c["tokens"])
    if c.get("text") is not None: return len(c["text"].encode("utf-8"))
    return 0


def main():
    res = {"note": "L1 candidate source-disjoint split from v13; no training; text has one source (same-source caveat)",
           "v13_dir": D, "modalities": {}, "leakage": {}}
    all_sources = {}
    for mod in ("image", "music", "video"):
        cards = load(mod)
        groups = defaultdict(list)
        for c in cards: groups[src(c)].append(c)
        sources = sorted(groups)
        # hold out last 4 image sources, last 2 music/video sources
        nhold = 4 if mod == "image" else 2
        hold = set(sources[-nhold:])
        train = [c for s in sources if s not in hold for c in groups[s]]
        dev = [c for s in sources if s in hold for c in groups[s]]
        res["modalities"][mod] = {
            "n_train_cards": len(train), "n_dev_cards": len(dev),
            "train_sources": [s for s in sources if s not in hold],
            "dev_sources": sorted(hold),
            "train_tokens": sum(toklen(c) for c in train),
            "dev_tokens": sum(toklen(c) for c in dev),
            "source_overlap": sorted(set(map(src, train)) & set(map(src, dev))),
            "dev_card_ids": [c.get("id") for c in dev],
            "dev_source_titles": {s: len(groups[s]) for s in sorted(hold)},
        }
        all_sources[mod] = sources
    cards = load("text")
    tr = [c for c in cards if c.get("split") == "train"]
    dv = [c for c in cards if c.get("split") == "dev"]
    res["modalities"]["text"] = {
        "n_train_cards": len(tr), "n_dev_cards": len(dv),
        "train_sources": sorted({src(c) for c in tr}), "dev_sources": sorted({src(c) for c in dv}),
        "train_tokens": sum(toklen(c) for c in tr), "dev_tokens": sum(toklen(c) for c in dv),
        "same_source": True,
        "note": "only one source (book_analects.txt); dev is same-source chunk holdout, not source-disjoint",
        "dev_card_ids": [c.get("id") for c in dv],
    }
    res["leakage"] = {m: bool(v.get("source_overlap")) for m, v in res["modalities"].items() if m != "text"}
    res["leakage"]["text_same_source"] = True
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({m: {k: v for k, v in res["modalities"][m].items() if k in ("n_train_cards", "n_dev_cards", "train_sources", "dev_sources", "train_tokens", "dev_tokens", "source_overlap", "same_source")} for m in res["modalities"]}, ensure_ascii=False, indent=1))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
