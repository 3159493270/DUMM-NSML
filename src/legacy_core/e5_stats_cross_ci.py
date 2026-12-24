# -*- coding: utf-8 -*-
"""E5 跨语料/噪声结果的 6-seed 统计与 95% CI（不产生新指标，只汇总已有 JSON）。"""
import json, os, math, random
HERE = os.path.dirname(os.path.abspath(__file__))


def load(n): return json.load(open(os.path.join(HERE, n), encoding="utf-8"))
def stats(xs):
    n = len(xs); m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n); t = 2.571 if n == 6 else 2.776 if n == 5 else 2.0
    random.seed(0); bs = sorted(sum(random.choice(xs) for _ in range(n)) / n for _ in range(2000))
    return {"n": n, "values": [round(x, 3) for x in xs], "mean": round(m, 4), "sd": round(sd, 4),
            "t_ci95": [round(m - t * se, 4), round(m + t * se, 4)],
            "boot_ci95": [round(bs[int(0.025 * 2000)], 4), round(bs[int(0.975 * 2000)], 4)]}


def main():
    out = {"note": "E5 cross-corpus/noise 6-seed stats/CI only; no new claim"}
    # E5ab: per-seed mean over 3 docs
    a = load("v84_e5ab_results.json"); b = load("v84b_e5ab_replication_results.json")
    docs = list(a["per_doc"].keys())
    full_seed, cor_seed = [], []
    for d in (a, b):
        nseed = len(next(iter(d["per_doc"].values()))["full"])
        for s in range(nseed):
            full_seed.append(sum(d["per_doc"][doc]["full"][s] for doc in docs) / len(docs))
            cor_seed.append(sum(d["per_doc"][doc]["corrupt"][s] for doc in docs) / len(docs))
    out["E5ab_cross_3docs"] = {"full_per_seed_mean": stats(full_seed), "corrupt_per_seed_mean": stats(cor_seed)}
    # E5y: original+replication
    y1 = load("v81_e5y_results.json")["runs"]; y2 = load("v81b_e5y_replication_results.json")["runs"]
    out["E5y_4noise_T20_64"] = {}
    for lab in ("noisy", "exact", "corrupt"):
        out["E5y_4noise_T20_64"][lab] = stats(y1[lab]["accs"] + y2[lab]["accs"])
    # E5z cross single doc
    z1 = load("v82_e5z_results.json")["runs"]; z2 = load("v82b_e5z_replication_results.json")["runs"]
    out["E5z_cross_Tutorial"] = {lab: stats(z1[lab]["accs"] + z2[lab]["accs"]) for lab in ("full", "corrupt")}
    open(os.path.join(HERE, "e5_stats_cross_ci.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: (vv["mean"] if isinstance(vv, dict) and "mean" in vv else {l: x["mean"] for l, x in vv.items()}) for kk, vv in v.items()} for k, v in out.items() if k != "note"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
