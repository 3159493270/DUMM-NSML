# -*- coding: utf-8 -*-
"""诊断 L1m 新留出 v2 在 KB v2 上的检索 miss；并看 top-2 合并能否过 must。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import asst_school_L1m_kb2 as M

kb = M.load_kb2(); hold = M.load_holdout2()


def bigr(s):
    s = "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
    return {s[i:i + 2] for i in range(max(0, len(s) - 1))}


def rank(q):
    qg = bigr(q); out = []
    for x in kb:
        g = bigr(x["prompt"]); u = len(qg | g); out.append((len(qg & g) / u if u else 0.0, x))
    return [x for s, x in sorted(out, key=lambda z: -z[0])]


top1 = top2 = 0
for h in hold:
    r = rank(h["prompt"]); a1 = r[0]["answer"]; a2 = r[0]["answer"] + " " + r[1]["answer"]
    m1 = all(c in a1 for c in h["must_contain"]); m2 = all(c in a2 for c in h["must_contain"])
    top1 += int(m1); top2 += int(m2)
    if not m1 or not m2:
        print(h["id"], h["prompt"], "must", h["must_contain"], "top1", r[0]["id"], repr(a1[:50]), "top2ok", m2, flush=True)
print("top1", round(top1 / len(hold), 3), "top2", round(top2 / len(hold), 3), flush=True)
