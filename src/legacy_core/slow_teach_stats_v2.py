# -*- coding: utf-8 -*-
"""慢教关键结果统计 v2：加入 L1MM v24 6seeds、v25/v26 消融、L1p 3seeds；小样本 t 近似。"""
import json, math, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
T = {3: 4.303, 6: 2.571, 2: 12.706}


def ci(vals):
    n = len(vals); m = st.mean(vals); sd = st.stdev(vals) if n > 1 else 0.0
    t = T.get(n, 1.96); h = t * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": round(m, 4), "sd": round(sd, 4), "ci95_low": round(m - h, 4), "ci95_high": round(m + h, 4)}


def load(fn): return json.load(open(os.path.join(HERE, fn), encoding="utf-8"))


def mm_metrics(runs):
    return {"probe_final": ci([r["probe_final"] for r in runs]),
            "dev_label_exact_mean": ci([r["dev_label_exact_mean"] for r in runs]),
            "text_dev_ce": ci([r["text_dev_ce"] for r in runs])}


out = {"note": "exploratory small-n summary v2; multimodal probe/dev same-source; not publication", "metrics": {}}
# v23 6 seeds
out["metrics"]["L1MM_v23_6seeds_v10"] = mm_metrics(load("asst_school_L1mm_v23_results.json")["runs"] + load("asst_school_L1mm_v23b_results.json")["runs"])
# v24 6 seeds
out["metrics"]["L1MM_v24_6seeds_v11"] = mm_metrics(load("asst_school_L1mm_v24_results.json")["runs"] + load("asst_school_L1mm_v24b_results.json")["runs"])
# ablations
out["metrics"]["L1MM_v25_3seeds_dropout_only"] = mm_metrics(load("asst_school_L1mm_v25_results.json")["runs"])
out["metrics"]["L1MM_v26_3seeds_wd_only"] = mm_metrics(load("asst_school_L1mm_v26_results.json")["runs"])
# v20 no reg
out["metrics"]["L1MM_v20_3seeds_no_reg"] = mm_metrics(load("asst_school_L1mm_v20_results.json")["runs"])
# L1p top5 reg copy RAG
runs = load("asst_school_L1p_results.json")["runs"]
out["metrics"]["L1p_top5_reg_copyRAG_3seeds"] = {
    "holdout_v2_must": ci([r["holdout_v2_must"] for r in runs]),
    "holdout_v2_exact": ci([r["holdout_v2_exact"] for r in runs]),
    "top5_retrieval_baseline": load("asst_school_L1p_results.json").get("top5_retrieval_baseline")}
# novel e/c 6 seeds
for tag, files in (("L1N_e_6seeds", ("asst_school_novel_e_results.json", "asst_school_novel_e_rep_results.json")),
                   ("L1N_c_6seeds", ("asst_school_novel_c_results.json", "asst_school_novel_c_rep_results.json"))):
    runs = []
    for f in files: runs += load(f)["runs"]
    out["metrics"][tag] = {"dev_ce": ci([r["dev_ce"] for r in runs]), "unigram_ce": runs[0].get("unigram_ce")}
# L1k
runs = load("asst_school_L1k_results.json")["runs"]
out["metrics"]["L1k_copy_RAG_3seeds"] = {"holdout_must": ci([r["holdout_must"] for r in runs]),
                                         "holdout_exact": ci([r["holdout_exact"] for r in runs]),
                                         "retrieval_baseline_must": 0.8889}
json.dump(out, open(os.path.join(HERE, "慢教-统计汇总-v2-20261221.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
