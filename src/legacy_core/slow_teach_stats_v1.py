# -*- coding: utf-8 -*-
"""慢教线关键结果 3/6-seed 均值、SD、95% CI（小样本 t 近似；探索性，不是论文统计）。"""
import json, math, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
T = {3: 4.303, 6: 2.571, 2: 12.706}


def ci(vals):
    n = len(vals); m = st.mean(vals); sd = st.stdev(vals) if n > 1 else 0.0
    t = T.get(n, 1.96); h = t * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": round(m, 4), "sd": round(sd, 4), "ci95_low": round(m - h, 4), "ci95_high": round(m + h, 4)}


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


out = {"note": "exploratory small-n summary; 3/6 seeds; same-source multimodal probe/dev; not publication", "metrics": {}}
# L1MM v23 6 seeds
runs = load("asst_school_L1mm_v23_results.json")["runs"] + load("asst_school_L1mm_v23b_results.json")["runs"]
out["metrics"]["L1MM_v23_6seeds"] = {
    "probe_final": ci([r["probe_final"] for r in runs]),
    "dev_label_exact_mean": ci([r["dev_label_exact_mean"] for r in runs]),
    "text_dev_ce": ci([r["text_dev_ce"] for r in runs])}
# L1MM v8/v22 feed
for tag, fn in (("L1MM_v8_feed_3seeds", "asst_school_L1mm_v8_results.json"), ("L1MM_v22_feed_3seeds", "asst_school_L1mm_v22_results.json")):
    runs = load(fn)["runs"]
    out["metrics"][tag] = {
        "train_label_exact_mean": ci([r["train_label_exact_mean"] for r in runs]),
        "dev_label_exact_mean": ci([r["dev_label_exact_mean"] for r in runs]),
        "text_dev_ce": ci([r["text_dev_ce"] for r in runs])}
# L1N-e 6 seeds / L1N-c 6 seeds
for tag, files in (("L1N_e_6seeds", ("asst_school_novel_e_results.json", "asst_school_novel_e_rep_results.json")),
                   ("L1N_c_6seeds", ("asst_school_novel_c_results.json", "asst_school_novel_c_rep_results.json"))):
    runs = []
    for f in files: runs += load(f)["runs"]
    out["metrics"][tag] = {"dev_ce": ci([r["dev_ce"] for r in runs]), "unigram_ce": runs[0].get("unigram_ce")}
# L1k copy-RAG old holdout 3 seeds
runs = load("asst_school_L1k_results.json")["runs"]
out["metrics"]["L1k_copy_RAG_3seeds"] = {"holdout_must": ci([r["holdout_must"] for r in runs]),
                                         "holdout_exact": ci([r["holdout_exact"] for r in runs]),
                                         "retrieval_baseline_must": 0.8889}
# L1n/L1o new holdout-2
for tag, fn in (("L1n_top5_3seeds", "asst_school_L1n_results.json"), ("L1o_top5_768_3seeds", "asst_school_L1o_results.json")):
    runs = load(fn)["runs"]
    out["metrics"][tag] = {"holdout_v2_must": ci([r["holdout_v2_must"] for r in runs]),
                           "holdout_v2_exact": ci([r["holdout_v2_exact"] for r in runs]),
                           "top5_retrieval_baseline": load(fn).get("top5_retrieval_baseline")}
json.dump(out, open(os.path.join(HERE, "慢教-统计汇总-v1-20261221.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
