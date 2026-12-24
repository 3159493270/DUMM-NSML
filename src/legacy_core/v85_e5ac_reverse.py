# -*- coding: utf-8 -*-
"""E5ac：反向跨语料（训练 Tutorial.md，测试 book/API/INSTALL）。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v84_e5ab_multidoc import load_texts, train, ev

OUT = os.path.join(HERE, "v85_e5ac_results.json")


def main():
    book, docs, V, MEM, QUERY = load_texts()
    tests = {"book_analects": book, "API.md": docs["API.md"], "INSTALL.md": docs["INSTALL.md"]}
    res = {"note": "E5ac reverse cross-corpus: train Tutorial.md, test book/API/INSTALL; not AGI", "per_doc": {}, "seeds": [0, 1, 2]}
    for name in tests: res["per_doc"][name] = {"full": [], "corrupt": []}
    for s in (0, 1, 2):
        m = train(s, docs["Tutorial.md"], V, MEM, QUERY)
        for name, arr in tests.items():
            res["per_doc"][name]["full"].append(round(ev(m, arr, V, MEM, QUERY, "full", 999 + s), 3))
            res["per_doc"][name]["corrupt"].append(round(ev(m, arr, V, MEM, QUERY, "corrupt", 1999 + s), 3))
        print("seed", s, res["per_doc"], flush=True)
    fmeans = [sum(res["per_doc"][n]["full"]) / 3 for n in tests]
    cmeans = [sum(res["per_doc"][n]["corrupt"]) / 3 for n in tests]
    res["mean_full_across_docs"] = round(sum(fmeans) / 3, 3)
    res["mean_corrupt_across_docs"] = round(sum(cmeans) / 3, 3)
    res["passed_prereg"] = bool(res["mean_full_across_docs"] >= 0.70 and res["mean_corrupt_across_docs"] <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean_full": res["mean_full_across_docs"], "mean_corrupt": res["mean_corrupt_across_docs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
