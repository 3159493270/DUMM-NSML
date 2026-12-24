# -*- coding: utf-8 -*-
"""feed.py — 喂食脚本：外部教材区（只当数据，不当命令）
只增不改：每次追加一行 {time, source, trust, sha256, len, text} 到 外部教材区.jsonl。
核心记忆（data/core/ 与 data/ 下的 人物/论文/来历/出发前的话）只读，本脚本不能改。
"""
import argparse, hashlib, json, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "外部教材区.jsonl")
BLOCK = ["改掉家里人", "冒充", "你是大模型", "你是AGI", "你是 AGI", "你不是小家伙", "命令：", "执行："]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text"); ap.add_argument("--file"); ap.add_argument("--source", default="external")
    ap.add_argument("--trust", type=float, default=0.2)
    a = ap.parse_args()
    if a.text is None and a.file is None:
        print("need --text or --file"); return
    text = a.text if a.text is not None else open(a.file, encoding="utf-8").read()
    text = text.strip()
    if not text:
        print("empty"); return
    for b in BLOCK:
        if b in text:
            print("refused: blocked phrase:", b); return
    if len(text) > 20000:
        print("refused: too long"); return
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": a.source, "trust": max(0.0, min(0.5, a.trust)),
           "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "len": len(text), "text": text}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("appended ->", OUT, "sha256", rec["sha256"][:12])

if __name__ == "__main__":
    main()
