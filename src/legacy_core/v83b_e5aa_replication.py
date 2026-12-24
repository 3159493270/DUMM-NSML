# -*- coding: utf-8 -*-
"""E5aa 复现：seeds 3/4/5，跨语料 + 3 字符噪声。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v83_e5aa_cross_noise import load_texts, train, ev

OUT = os.path.join(HERE, "v83b_e5aa_replication_results.json")


def main():
    book, doc, V, MEM, QUERY = load_texts()
    res = {"note": "E5aa replication seeds 3/4/5; cross-corpus + 3-char noise; not AGI", "runs": {}}
    for variant in ("noisy", "exact", "corrupt"):
        accs = []
        for s in (3, 4, 5):
            m = train(s, book, V, MEM, QUERY); accs.append(round(ev(m, doc, V, MEM, QUERY, variant, 1999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    n = res["runs"]["noisy"]["mean"]; e = res["runs"]["exact"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(n >= 0.70 and e >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
