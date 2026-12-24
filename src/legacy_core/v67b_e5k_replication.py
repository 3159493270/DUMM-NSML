# -*- coding: utf-8 -*-
"""E5k 复现：seeds 3/4/5，硬 argmax 指针 + 训练期位置监督。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v67_e5k_hard_pointer import run

OUT = os.path.join(HERE, "v67b_e5k_replication_results.json")


def main():
    res = {"note": "E5k replication seeds 3/4/5; hard pointer; training location aux; not AGI", "runs": {}}
    for variant in ("full", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (3, 4, 5)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
