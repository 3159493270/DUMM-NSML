# -*- coding: utf-8 -*-
"""E5 关键结果的 6-seed 汇总统计与 95% CI（论文级统计最低要求；不改结果）。"""
import json, os, math, random
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def accs(d, label):
    r = d["runs"]
    if isinstance(r[label], list): return r[label]
    return r[label]["accs"]


def stats(xs):
    n = len(xs); mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var); se = sd / math.sqrt(n)
    tcrit = 2.571 if n == 6 else 2.776 if n == 5 else 2.0  # n=6 t(.975,5)
    ci = [round(mean - tcrit * se, 4), round(mean + tcrit * se, 4)]
    # bootstrap percentile CI of mean
    random.seed(0); bs = []
    for _ in range(2000):
        bs.append(sum(random.choice(xs) for _ in range(n)) / n)
    bs.sort(); bci = [round(bs[int(0.025 * len(bs))], 4), round(bs[int(0.975 * len(bs))], 4)]
    return {"n": n, "values": [round(x, 3) for x in xs], "mean": round(mean, 4), "sd": round(sd, 4),
            "t_ci95": ci, "boot_ci95": bci}


def combine(files, labels):
    out = {}
    for lab in labels:
        xs = []
        for f in files: xs.extend(accs(load(f), lab))
        out[lab] = stats(xs)
    return out


def main():
    res = {"note": "E5 6-seed stats/CI only (no new claim; paper-grade seed count partial)", "experiments": {}}
    res["experiments"]["E5x_T20_3noise_128"] = combine(["v80_e5x_results.json", "v80b_e5x_replication_results.json"], ["noisy", "exact", "corrupt"])
    res["experiments"]["E5w_T20_3noise_64"] = combine(["v79_e5w_results.json", "v79b_e5w_replication_results.json"], ["noisy", "exact", "corrupt"])
    res["experiments"]["E5l_hard_32"] = combine(["v68_e5l_results.json", "v68b_e5l_replication_results.json"], ["full", "corrupt"])
    res["experiments"]["E5n_hard_128"] = combine(["v70_e5n_results.json", "v70b_e5n_replication_results.json"], ["full", "corrupt"])
    # 效应量（full/corrupt）
    for k, e in res["experiments"].items():
        if "corrupt" in e:
            main_key = "noisy" if "noisy" in e else "full"
            e["effect_vs_corrupt"] = round(e[main_key]["mean"] - e["corrupt"]["mean"], 4)
    open(os.path.join(HERE, "e5_stats_ci.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: vv["mean"] for kk, vv in v.items() if isinstance(vv, dict)} for k, v in res["experiments"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
