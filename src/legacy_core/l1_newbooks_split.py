# -*- coding: utf-8 -*-
"""l1_newbooks_split.py: build source-disjoint real Chinese text L1 cards from new Gutenberg books.
Held-out exam source = 红楼梦; train sources = 三国/西游/水浒/诗经/唐诗. No training.
"""
import hashlib, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "教材", "新书候选-20261222")
OUT_MAN = os.path.join(HERE, "l1_newbooks_split.json")
OUT_CARDS = os.path.join(HERE, "l1_newbooks_cards.json")
TAG_TEXT, EOS = 259, 260
CARD_BYTES = 128
TRAIN_BOOKS = ["三国演义_中文.txt", "西游记_中文.txt", "水浒传_中文.txt", "诗经_中文.txt", "唐诗三百首_中文.txt"]
EXAM_BOOK = "红楼梦_中文.txt"
SAVE_TRAIN = 1500
SAVE_DEV = 60


def strip_gutenberg(t):
    m = re.search(r"\*\*\* START OF (?:THE PROJECT GUTENBERG EBOOK|THIS PROJECT GUTENBERG EBOOK).*? \*\*\*", t)
    if m: t = t[m.end():]
    m = re.search(r"\*\*\* END OF (?:THE PROJECT GUTENBERG EBOOK|THIS PROJECT GUTENBERG EBOOK).*?\*\*\*", t)
    if m: t = t[:m.start()]
    return t


def chunk_bytes(b):
    out = []
    for i in range(0, len(b) - CARD_BYTES + 1, CARD_BYTES):
        c = b[i:i + CARD_BYTES]
        if any(x >= 32 for x in c) and c.count(b" ") < CARD_BYTES * 0.9:
            out.append(list(c))
    return out


def main():
    rng = random.Random(20261251)
    man = {"note": "source-disjoint Chinese text cards from new public-domain books; exam=红楼梦 held out entirely; no training",
           "card_bytes": CARD_BYTES, "V": 261, "TAG_TEXT": TAG_TEXT, "EOS": EOS, "sources": {}, "train_books": TRAIN_BOOKS, "exam_book": EXAM_BOOK}
    train_cards = []; dev_cards = []
    for fn in TRAIN_BOOKS:
        p = os.path.join(D, fn); raw = open(p, "rb").read()
        t = strip_gutenberg(raw.decode("utf-8", errors="ignore")); b = t.encode("utf-8")
        cards = chunk_bytes(b); sha = hashlib.sha256(raw).hexdigest()
        keep = cards if len(cards) <= SAVE_TRAIN // len(TRAIN_BOOKS) else rng.sample(cards, SAVE_TRAIN // len(TRAIN_BOOKS))
        for c in keep: train_cards.append({"book": fn, "tokens": c})
        man["sources"][fn] = {"role": "train", "sha256": sha, "raw_bytes": len(raw), "chars": len(t), "n_cards": len(cards), "saved": len(keep)}
        print(fn, "chars", len(t), "cards", len(cards), "saved", len(keep), flush=True)
    p = os.path.join(D, EXAM_BOOK); raw = open(p, "rb").read()
    t = strip_gutenberg(raw.decode("utf-8", errors="ignore")); b = t.encode("utf-8")
    cards = chunk_bytes(b); sha = hashlib.sha256(raw).hexdigest()
    keep = rng.sample(cards, min(SAVE_DEV, len(cards)))
    for c in keep: dev_cards.append({"book": EXAM_BOOK, "tokens": c})
    man["sources"][EXAM_BOOK] = {"role": "exam", "sha256": sha, "raw_bytes": len(raw), "chars": len(t), "n_cards": len(cards), "saved": len(keep)}
    print(EXAM_BOOK, "chars", len(t), "cards", len(cards), "saved", len(keep), flush=True)
    man["train_cards"] = len(train_cards); man["dev_cards"] = len(dev_cards)
    man["source_overlap"] = sorted({c["book"] for c in train_cards} & {c["book"] for c in dev_cards})
    open(OUT_MAN, "w", encoding="utf-8").write(json.dumps(man, ensure_ascii=False, indent=1))
    open(OUT_CARDS, "w", encoding="utf-8").write(json.dumps({"note": "cards bytes; exam=红楼梦; train=other 5 books", "train": train_cards, "dev": dev_cards}, ensure_ascii=False))
    print("WROTE", OUT_MAN, OUT_CARDS, man["train_cards"], man["dev_cards"], "overlap", man["source_overlap"], flush=True)


if __name__ == "__main__":
    main()
