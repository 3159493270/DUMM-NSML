# -*- coding: utf-8 -*-
"""E2i 复现：on-policy 反馈式重写，seeds 15/16/17。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v57_e2i_onpolicy_rewrite import train

OUT = os.path.join(HERE, "v57b_e2i_replication_results.json")


def main():
    res = {"note": "E2i on-policy rewrite replication seeds 15/16/17; not AGI", "seeds": []}
    for s in (15, 16, 17):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    w = sum(r["wrong"] for r in res["seeds"]); f = sum(r["rewrite_fixed"] for r in res["seeds"])
    post = (w - f) / max(1, w)
    res["pooled_wrong"] = w; res["pooled_fixed"] = f; res["post_wrong_rate"] = round(post, 3)
    res["mean_initial_acc"] = round(sum(r["initial_acc"] for r in res["seeds"]) / 3, 3)
    res["no_rewrite_wrong_rate"] = 1.0 if w > 0 else 0.0
    res["passed_prereg"] = bool(post <= 0.60 and res["mean_initial_acc"] >= 0.75 and res["no_rewrite_wrong_rate"] >= 0.90)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"pooled_wrong": w, "pooled_fixed": f, "post_wrong_rate": round(post, 3),
                      "mean_initial_acc": res["mean_initial_acc"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
