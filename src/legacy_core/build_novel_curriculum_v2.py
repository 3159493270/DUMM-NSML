# -*- coding: utf-8 -*-
"""中文小说线 v2：把 G:\\_memory\\她的稿子 下全部 .md 文本只读复制进教材；
3 篇怪谈留作 dev 故事，其余全部 train（含笔记/稿子，扩大语料）；不改原库。"""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "教材", "扩展", "v7"); SRC = r"G:\_memory\她的稿子"
files = sorted(glob.glob(os.path.join(SRC, "*.md")))
dev_names = {"第二篇-巷口喊人的那个.md", "怪谈-应声井-第三条.md", "怪谈·梵醺儿·一醉不醒.md"}
cards = []
for i, p in enumerate(files):
    text = open(p, encoding="utf-8").read().strip()
    if not text: continue
    name = os.path.basename(p)
    cards.append({"id": f"doc-{i:02d}", "title": os.path.splitext(name)[0], "source": p, "text": text,
                  "split": "dev" if name in dev_names else "train"})
chars = sorted({c for c in "".join(c["text"] for c in cards) if c not in "\r\n"})
vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<sep>": 3}
for j, c in enumerate(chars, start=4): vocab[c] = j
json.dump({"note": "中文文本/怪谈教材 v2：G:\\_memory\\她的稿子 全部 .md 只读复制；3 篇留 dev，其余 train；不改原库",
           "cards": cards, "n": len(cards), "chars": len(chars),
           "splits": {"train": sum(1 for c in cards if c["split"] == "train"), "dev": sum(1 for c in cards if c["split"] == "dev")},
           "dev_titles": sorted(c["title"] for c in cards if c["split"] == "dev")},
          open(os.path.join(OUT, "novel_v2_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump({"vocab": vocab}, open(os.path.join(OUT, "novel_v2_vocab.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"n": len(cards), "chars": len(chars), "V": len(vocab),
                  "splits": {"train": sum(1 for c in cards if c["split"] == "train"), "dev": sum(1 for c in cards if c["split"] == "dev")},
                  "dev_titles": sorted(c["title"] for c in cards if c["split"] == "dev")}, ensure_ascii=False, indent=1))
