# -*- coding: utf-8 -*-
"""E5n 复现：seeds 3/4/5，128 字符记忆硬指针。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v70_e5n_memory128 import train, eval_acc

OUT = os.path.join(HERE, "v70b_e5n_replication_results.json")


def main():
    res = {"note": "E5n replication seeds 3/4/5; 128-char memory hard pointer; not AGI", "runs": {"full": [], "corrupt": []}}
    for s in (3, 4, 5):
        m, arr, split = train(s)
        f = round(eval_acc(m, arr, split, "full", 2999 + s), 3); c = round(eval_acc(m, arr, split, "corrupt", 3999 + s), 3)
        res["runs"]["full"].append(f); res["runs"]["corrupt"].append(c); print(s, f, c, flush=True)
    fm = round(sum(res["runs"]["full"]) / 3, 3); cm = round(sum(res["runs"]["corrupt"]) / 3, 3)
    res["mean"] = {"full": fm, "corrupt": cm}
    res["passed_prereg"] = bool(fm >= 0.80 and cm <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
