# -*- coding: utf-8 -*-
"""v34-P4 预注册：预算16 的新 seeds 9/10/11 复现。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_p3_budget16 import run

OUT = os.path.join(HERE, "v34_p4_results.json")


def main():
    res = {"note": "v34-P4 budget16 replication seeds 9/10/11; not AGI", "runs": {}}
    for variant in ("full", "raw_context", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (9, 10, 11)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; r = res["runs"]["raw_context"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and r <= 0.35 and f - r >= 0.40 and c <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
