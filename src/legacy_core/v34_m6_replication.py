# -*- coding: utf-8 -*-
"""v34-M6：用新 seeds 3,4,5 复现 M4 的记忆内容/回放结论（不主张 type 必要）。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_m4_random_mapping import run

OUT = os.path.join(HERE, "v34_m6_replication_results.json")


def main():
    res = {"note": "v34-M6 independent-seed replication; not AGI", "runs": {}}
    for name, variant, replay in (("full_replay", "full", True), ("full_noreplay", "full", False), ("corrupt", "corrupt", True)):
        rs = [run(variant, replay, s) for s in (3, 4, 5)]
        res["runs"][name] = {"seeds": rs, "mean": {k: round(sum(x[k] for x in rs) / 3, 3) for k in ("A_before", "A_after", "B_after")}}
        print(name, res["runs"][name]["mean"], flush=True)
    f = res["runs"]["full_replay"]["mean"]; nr = res["runs"]["full_noreplay"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(
        f["A_after"] >= 0.75 and f["B_after"] >= 0.75 and
        nr["A_after"] < nr["A_before"] - 0.10 and
        c["A_after"] <= 0.50 and c["B_after"] <= 0.50)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
