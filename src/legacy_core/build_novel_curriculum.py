# -*- coding: utf-8 -*-
"""把本机中文怪谈小说（G:\\_memory\\她的稿子\\*.md，只读）做成扩展教材 v7/novel_cards.json；
不改 G:\\_memory；保存独立字符词表与 train/dev 故事切分。"""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "教材", "扩展", "v7"); SRC = r"G:\_memory\她的稿子"
os.makedirs(OUT, exist_ok=True)

files = sorted(glob.glob(os.path.join(SRC, "怪谈*.md")) + glob.glob(os.path.join(SRC, "第一期-脚本-*.md"))
               + glob.glob(os.path.join(SRC, "第二篇-*.md")) + glob.glob(os.path.join(SRC, "夜里喊名字.md")))
cards = []
for i, p in enumerate(files):
    text = open(p, encoding="utf-8").read().strip()
    if not text: continue
    cards.append({"id": f"novel-{i:02d}", "title": os.path.splitext(os.path.basename(p))[0],
                  "source": p, "text": text, "split": "train" if i < len(files) - 3 else "dev"})
chars = sorted({c for c in "".join(c["text"] for c in cards) if c not in "\r\n"})
vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<sep>": 3}
for j, c in enumerate(chars, start=4): vocab[c] = j
json.dump({"note": "中文怪谈小说教材（只读 G:\\_memory\\她的稿子；复制文本进教材；不改原库）；故事级 train/dev",
           "cards": cards, "n": len(cards), "chars": len(chars),
           "splits": {"train": sum(1 for c in cards if c["split"] == "train"), "dev": sum(1 for c in cards if c["split"] == "dev")}},
          open(os.path.join(OUT, "novel_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump({"vocab": vocab, "V": len(vocab)} if False else {"vocab": vocab}, open(os.path.join(OUT, "novel_vocab.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"n": len(cards), "chars": len(chars), "V": len(vocab), "splits": {"train": sum(1 for c in cards if c["split"] == "train"), "dev": sum(1 for c in cards if c["split"] == "dev")},
                  "titles": [c["title"] for c in cards]}, ensure_ascii=False, indent=1))
