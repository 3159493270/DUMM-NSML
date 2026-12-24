# -*- coding: utf-8 -*-
"""E3r：混合 9 类任务的外挂 RAG 精确查表上界。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v51_e3l_mixed12 import get_protos, LB

OUT = os.path.join(HERE, "v55_e3r_results.json")


def main():
    P = get_protos(); C = len(P)
    # 外部字典：每个 prototype token 序列 → 当前 episode 随机标签（先固定一次映射做 256 次查询）
    # 为覆盖随机映射，做 256 个 episode；RAG 在每个 episode 重建外部字典，查表直接读标签。
    import torch
    g = torch.Generator().manual_seed(1234)
    top1 = ans = 0; n = 256
    for _ in range(n):
        mapping = torch.randperm(C, generator=g).tolist()
        c = int(torch.randint(0, C, (1,), generator=g))
        table = {tuple(p): LB + mapping[j] for j, (p, pt) in enumerate(P)}
        q = tuple(P[c][0])
        hit = q in table
        top1 += int(hit)
        ans += int(hit and table[q] == LB + mapping[c])
    res = {"note": "E3r external RAG exact-lookup upper baseline; not trained; not full E3/AGI",
           "n": n, "retrieval_top1": round(top1 / n, 3), "answer_acc": round(ans / n, 3),
           "shared_e3o_mean": 0.997, "shared_within_005_of_rag": bool(0.997 >= ans / n - 0.05),
           "passed_prereg": bool(top1 / n >= 0.95 and ans / n >= 0.95)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
