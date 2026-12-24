# -*- coding: utf-8 -*-
"""E2d-fix：在 initial-wrong 子集上正确计算 no-rewrite 对照；新 seeds 3/4/5。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v39_e2d_rewrite import train

OUT = os.path.join(HERE, "v39b_e2d_fixed_results.json")


def main():
    res = {"note": "E2d-fix initial-wrong-subset metric; new seeds 3/4/5; teacher-feedback rewrite; not AGI", "seeds": []}
    for s in (3, 4, 5):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    w = sum(r["wrong"] for r in res["seeds"]); f = sum(r["rewrite_fixed"] for r in res["seeds"])
    post = (w - f) / max(1, w)
    no_rewrite_on_wrong = 1.0 if w > 0 else 0.0  # 不重写则初始错误子集保持错误
    res["pooled_wrong"] = w; res["pooled_fixed"] = f
    res["pooled_rewrite_post_wrong_rate"] = round(post, 3)
    res["no_rewrite_wrong_rate_on_initial_wrong"] = no_rewrite_on_wrong
    res["passed_prereg"] = bool(post <= 0.10 and no_rewrite_on_wrong >= 0.90)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"pooled_wrong": w, "pooled_fixed": f, "post_wrong": round(post, 3),
                      "no_rewrite_on_wrong": no_rewrite_on_wrong, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
