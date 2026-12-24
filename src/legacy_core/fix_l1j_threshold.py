# -*- coding: utf-8 -*-
"""修正 L1j 结果 JSON 的 passed 标记：预注册要求每 seed holdout_must>=0.80，脚本误用了 0.70。"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(HERE, "asst_school_L1j_results.json")
d = json.load(open(p, encoding="utf-8"))
for r in d["runs"]:
    r["passed_seed"] = bool(float(r["holdout_must"]) >= 0.80)
d["all_seeds_passed"] = bool(all(r["passed_seed"] for r in d["runs"]))
d["passed_prereg"] = bool(d["all_seeds_passed"])
d["correction_note"] = "v1: script used 0.70 threshold by mistake; pre-registered L1j threshold is 0.80 per seed; seed 20261223 holdout_must=0.7778 fails; corrected flags only, results unchanged."
json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "passed_seed": r["passed_seed"]} for r in d["runs"]],
                  "mean_holdout_must": d["mean_holdout_must"], "passed_prereg": d["passed_prereg"], "note": d["correction_note"]}, ensure_ascii=False, indent=1))
