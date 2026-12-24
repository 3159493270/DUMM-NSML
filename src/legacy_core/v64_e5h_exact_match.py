# -*- coding: utf-8 -*-
"""E5h：精确 token 匹配 pointer 基线（真实文本随机位置检索）。"""
import json, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v64_e5h_results.json")
MLEN = 32; QLEN = 16


def predict(mem, q):
    best_score, best_p = -1, 0
    for p in range(0, MLEN - QLEN):
        score = sum(int(mem[p + i] == q[i]) for i in range(QLEN))
        if score > best_score:
            best_score, best_p = score, p
    return int(mem[best_p + QLEN]), best_score


def main():
    arr = load_arr(); split = int(len(arr) * 0.8)
    vstarts = list(range(split, len(arr) - MLEN, 64))
    g = torch.Generator().manual_seed(999); res = {"note": "E5h exact token-match pointer baseline; not learned; not AGI", "n": 256}
    for variant in ("full", "corrupt"):
        ok = n = 0; scores = []
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=g))]
            mem = arr[s:s + MLEN]
            p = int(torch.randint(0, MLEN - QLEN, (1,), generator=g))
            q = mem[p:p + QLEN]; y = mem[p + QLEN]
            if variant == "corrupt":
                s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=g)); mem = arr[s2:s2 + MLEN]
            pred, sc = predict(mem, q); ok += int(pred == y); n += 1; scores.append(sc)
        res[variant] = {"acc": round(ok / n, 3), "mean_match_score": round(sum(scores) / len(scores), 2)}
    res["passed_prereg"] = bool(res["full"]["acc"] >= 0.80 and res["corrupt"]["acc"] <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
