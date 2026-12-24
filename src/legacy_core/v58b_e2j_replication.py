# -*- coding: utf-8 -*-
"""E2j 复现：gate + on-policy rewrite，seeds 3/4/5。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v58_e2j_integrated import train

OUT = os.path.join(HERE, "v58b_e2j_replication_results.json")


def main():
    res = {"note": "E2j replication seeds 3/4/5; not AGI", "seeds": []}
    for s in (3, 4, 5):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in ("gate", "new_init", "post_wrong_rate")}
    w = sum(r["new_wrong"] for r in res["seeds"]); f = sum(r["rewrite_fixed"] for r in res["seeds"])
    res["pooled_wrong"] = w; res["pooled_fixed"] = f; res["pooled_post_wrong"] = round((w - f) / max(1, w), 3)
    res["passed_prereg"] = bool(res["mean"]["gate"] >= 0.85 and res["mean"]["new_init"] >= 0.75 and res["pooled_post_wrong"] <= 0.60)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "pooled": [w, f, res["pooled_post_wrong"]], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
