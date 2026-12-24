# -*- coding: utf-8 -*-
"""E2h 复现：新颖性写门控，seeds 3/4/5。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v56_e2h_novelty_gate import train

OUT = os.path.join(HERE, "v56b_e2h_replication_results.json")


def main():
    res = {"note": "E2h replication seeds 3/4/5; novelty gate; not AGI", "seeds": []}
    for s in (3, 4, 5):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in ("gate_decision", "new_readback", "always_skip_new")}
    res["passed_prereg"] = bool(res["mean"]["gate_decision"] >= 0.85 and res["mean"]["new_readback"] >= 0.75 and res["mean"]["always_skip_new"] <= 0.25)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
