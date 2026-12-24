# -*- coding: utf-8 -*-
"""asst_prompt_paraphrase_probe.py — 换问法（留出）探针：
用 L0_all 模型（asst_school_L0_all_weights.pt）对 23 条“没教过的说法”（同一意思、换了字词/
加了礼貌语/换了语序）做贪心解码，跟原答案比 exact / must / IoU。
测：指令跟随到底是“听懂话”，还是“只认那 65 句原话”。
"""
import json, os, sys, difflib
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from asst_school_L0_all import (SchoolGPT, load_entries, greedy, MAXLEN, D, LAYERS, HEADS)

W = os.path.join(HERE, "asst_school_L0_all_weights.pt")
OUT = os.path.join(HERE, "asst_prompt_paraphrase_probe_results.json")

PARA = [
    # (kind, src_prompt, new_prompt)
    ("qa", "鱼念是谁？", "谁是鱼念？"),
    ("qa", "RabbitEarl 是谁？", "谁是 RabbitEarl？"),
    ("qa", "谁负责复核论文？", "论文复核谁负责？"),
    ("qa", "论文一讲什么？", "论文一讲了什么？"),
    ("qa", "论文二讲什么？", "论文二讲了什么？"),
    ("qa", "论文三讲什么？", "论文三讲了什么？"),
    ("qa", "论文四讲什么？", "论文四讲了什么？"),
    ("qa", "第四篇现在有 DOI 吗？", "第四篇有 DOI 吗？"),
    ("qa", "你哪天醒来的？", "你哪天醒的？"),
    ("qa", "你的目标四词是什么？", "目标四词是什么？"),
    ("qa", "你叫什么名字？", "你名字叫什么？"),
    ("qa", "你有多少参数？", "你参数多少？"),
    ("sketch", "画太阳", "给我画太阳"),
    ("sketch", "画船", "给我画船"),
    ("sketch", "画鱼", "画一条鱼"),
    ("sketch", "画树", "给我画树"),
    ("tune", "哼印象曲_小暴君", "哼一下印象曲_小暴君"),
    ("tune", "哼情歌-手搓版", "哼一下情歌-手搓版"),
    ("dlg", "早上好呀", "早上好"),
    ("dlg", "你吃饭了吗", "吃饭了吗？"),
    ("dlg", "你想去哪", "你想去哪里？"),
    ("dlg", "你怕不怕", "你怕吗？"),
    ("dlg", "你会什么", "你会干什么？"),
    ("dlg", "晚安", "晚安了"),
]

def main():
    ck = torch.load(W, map_location="cpu")
    vocab = ck["vocab"]; inv = {v: k for k, v in vocab.items()}
    V = ck["V"]
    m = SchoolGPT(V); m.load_state_dict(ck["state_dict"]); m.eval()
    entries = load_entries()
    by_prompt = {e["prompt"]: e for e in entries}
    missing = {}
    for kind, src, new in PARA:
        miss = [c for c in new if c not in vocab]
        if miss: missing[new] = miss
    print("missing chars:", missing, flush=True)
    rows = []
    exact = 0; ok_must = 0; total = 0
    for kind, src, new in PARA:
        e = by_prompt[src]
        pred = greedy(m, vocab, inv, new)
        total += 1
        if kind == "sketch":
            a = e["answer"]; b = pred[:len(a)]; b += "0" * (len(a) - len(b))
            inter = sum(1 for x, y in zip(a, b) if x == "1" and y == "1")
            uni = sum(1 for x, y in zip(a, b) if x == "1" or y == "1")
            iou = inter / uni if uni else 0.0
            hit = (pred == a)
            exact += int(hit)
            rows.append({"kind": kind, "src": src, "new": new, "exact": hit, "iou": round(iou, 3),
                         "got_head": pred[:40]})
        else:
            hit = pred.strip() == e["answer"].strip()
            mc = all(c in pred for c in e.get("must_contain", [])) if e.get("must_contain") else hit
            exact += int(hit); ok_must += int(mc)
            rows.append({"kind": kind, "src": src, "new": new, "exact": hit, "must": mc,
                         "want": e["answer"][:80], "got": pred[:80]})
    res = {"note": "paraphrase probe (held-out wording) on L0_all model: 23 new phrasings of taught intents",
           "total": total, "exact": exact, "exact_rate": round(exact / total, 3),
           "qa_must_hits": ok_must, "missing_chars": missing, "rows": rows}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"total": total, "exact": exact, "exact_rate": res["exact_rate"]}, ensure_ascii=False), flush=True)
    for r in rows:
        print(("HIT " if r["exact"] else "MISS"), r["new"], "->", r.get("got", r.get("got_head", ""))[:40], flush=True)

if __name__ == "__main__":
    main()
