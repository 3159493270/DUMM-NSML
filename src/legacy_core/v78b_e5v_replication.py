# -*- coding: utf-8 -*-
"""E5v 复现：seeds 3/4/5，温度 T=20 软读出。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v78_e5v_temperature import train, ev

OUT = os.path.join(HERE, "v78b_e5v_replication_results.json")


def main():
    res = {"note": "E5v replication seeds 3/4/5; T=20 soft readout; not AGI", "runs": {}}
    for variant in ("full", "corrupt"):
        accs = []
        for s in (3, 4, 5):
            m, arr, split = train(s); accs.append(round(ev(m, arr, split, variant, 1999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
