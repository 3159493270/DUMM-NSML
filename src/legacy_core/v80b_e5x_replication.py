# -*- coding: utf-8 -*-
"""E5x 复现：seeds 3/4/5，128 字符记忆 + 3 字符噪声 + T=20 软读出。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v80_e5x_128_temp_noisy import train, ev

OUT = os.path.join(HERE, "v80b_e5x_replication_results.json")


def main():
    res = {"note": "E5x replication seeds 3/4/5; T=20 + 3-noise 128-char memory; not AGI", "runs": {}}
    for variant in ("noisy", "exact", "corrupt"):
        accs = []
        for s in (3, 4, 5):
            m, arr, split = train(s); accs.append(round(ev(m, arr, split, variant, 1999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    n = res["runs"]["noisy"]["mean"]; e = res["runs"]["exact"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(n >= 0.70 and e >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
