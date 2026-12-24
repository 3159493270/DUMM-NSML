# -*- coding: utf-8 -*-
"""E3c：E3b 协议新 seeds 3/4/5 复现。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v43b_e3a_fixed_corrupt import run

OUT = os.path.join(HERE, "v43c_e3b_replication_results.json")


def main():
    res = {"note": "E3b replication seeds 3/4/5; text+image+audio+memory; not full E3/AGI", "runs": {}}
    for variant in ("full", "no_memory", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (3, 4, 5)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; nm = res["runs"]["no_memory"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.75 and nm <= 0.35 and c <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
