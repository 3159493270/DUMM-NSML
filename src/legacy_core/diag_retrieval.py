# -*- coding: utf-8 -*-
"""诊断：几种检索相似度在冻结留出 18 上的 must_contain（仅诊断，不用于训练/不宣称泛化）。"""
import difflib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import asst_school_L1f_rag as F1

para = F1.load_para(); hold = F1.load_holdout(); kb = para


def bigr(s, n=2):
    s = "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def score(q, c, name):
    if name == "bigram_jaccard":
        a, b = bigr(q, 2), bigr(c, 2); u = len(a | b); return len(a & b) / u if u else 0.0
    if name == "trigram_jaccard":
        a, b = bigr(q, 3), bigr(c, 3); u = len(a | b); return len(a & b) / u if u else 0.0
    if name == "charset_jaccard":
        a, b = set(q), set(c); u = len(a | b); return len(a & b) / u if u else 0.0
    if name == "seq_ratio":
        return difflib.SequenceMatcher(None, q, c).ratio()
    if name == "contains_chars":
        return sum(1 for ch in set(q) if ch in c) / max(1, len(set(q)))


names = ["bigram_jaccard", "trigram_jaccard", "charset_jaccard", "seq_ratio", "contains_chars"]
for nm in names:
    ok = 0; rows = []
    for h in hold:
        best = max(kb, key=lambda x: score(h["prompt"], x["prompt"], nm))
        m = all(c in best["answer"] for c in h["must_contain"])
        ok += int(m)
        if not m: rows.append((h["id"], best["id"], best["answer"]))
    print(nm, round(ok / len(hold), 3), "misses", rows, flush=True)
