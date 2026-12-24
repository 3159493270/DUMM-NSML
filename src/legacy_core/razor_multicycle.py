# -*- coding: utf-8 -*-
"""DLMPA-MultiCycle: four projects (base probe / feed+educate / exam) in multiple cycles; stop on big anomaly (good or bad).
Reuses stress model/data (D64,H128,batch48,470 train/114 dev, practice 2). Mechanism unchanged.
Pre-registered: DLMPA-MultiCycle-预注册-20261221.md. Monitoring test; not architecture proof."""
import json, os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import razor_stress as S

OUT = os.path.join(HERE, "razor_multicycle_long_results.json")
SEEDS = [20261221, 20261222, 20261223]
CYCLE_ROUNDS, CYCLES = 50, 8
DEVICE = torch.device("cpu")
# fixed probe: 16 per modality from train
PROBE = []
for mod in S.MODS:
    PROBE += [(m, l, t) for (m, l, t) in S.TRAIN if m == mod][:16]


@torch.no_grad()
def eval_set(m, data, mem_on):
    m.eval(); X, Y = S.collate(data); X = X.to(DEVICE); Y = Y.to(DEVICE)
    logits, _ = m(X, mem_on=mem_on); loss = float(F.cross_entropy(logits, Y))
    acc = float((logits.argmax(-1) == Y).float().mean())
    per = {}
    for mod, lab in S.LABEL.items():
        idx = (Y == lab)
        if idx.any(): per[mod] = round(float((logits[idx].argmax(-1) == Y[idx]).float().mean()), 4)
    return round(loss, 4), round(acc, 4), per


def train_cycle(m, opt, seed, cycle, mem_stats):
    for r in range(CYCLE_ROUNDS):
        rnd = (cycle - 1) * CYCLE_ROUNDS + r + 1
        m.train()
        X, Y = S.make_diet_batch(seed, rnd, 0); X = X.to(DEVICE); Y = Y.to(DEVICE)
        logits, x = m(X, mem_on=False); loss_feed = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss_feed.backward(); opt.step()
        with torch.no_grad():
            l2, _ = m(X, mem_on=False); p = torch.softmax(l2, -1); conf, pred = p.max(-1)
            mem_stats["writes"] += m.mem.write(x, pred, conf)
        for k in range(2):
            Xp, Yp = S.make_diet_batch(seed, rnd, 50000 + k * 10000); Xp = Xp.to(DEVICE); Yp = Yp.to(DEVICE)
            lp, _ = m(Xp, mem_on=True); loss_p = F.cross_entropy(lp, Yp)
            opt.zero_grad(); loss_p.backward(); opt.step()
        if not torch.isfinite(loss_feed):
            return False, "nan_feed_loss"
    return True, None


def main():
    res = {"note": "DLMPA-MultiCycle-Long: four projects / 8 cycles / stop on big anomaly; same no-cap mechanism; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-MultiCycle-Long-预注册-20261221.md", "device": str(DEVICE),
           "cycle_rounds": CYCLE_ROUNDS, "max_cycles": CYCLES, "seeds": SEEDS,
           "thresholds": {"overall_abs": 0.10, "modality_abs": 0.25},
           "probe_size": len(PROBE), "runs": [], "stopped": False, "anomaly": None}
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = S.StressModel().to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=S.LR)
        ms = {"writes": 0}
        run = {"seed": seed, "cycles": [], "stopped": False, "anomaly": None}
        for cyc in range(1, CYCLES + 1):
            # 摸底（固定 train probe）
            b_full = eval_set(m, PROBE, True); b_off = eval_set(m, PROBE, False)
            # 喂养 + 教育
            ok, err = train_cycle(m, opt, seed, cyc, ms)
            if not ok:
                run["stopped"] = True; run["anomaly"] = err; res["stopped"] = True; res["anomaly"] = err; break
            # 考试（冻结 TEST）
            e_full = eval_set(m, S.TEST, True); e_off = eval_set(m, S.TEST, False)
            entry = {"cycle": cyc, "baseline_full_acc": b_full[1], "baseline_memoff_acc": b_off[1],
                     "exam_full_acc": e_full[1], "exam_memoff_acc": e_off[1], "exam_per_mod": e_full[2],
                     "memory_neurons": m.mem.active_neurons(), "writes_total": ms["writes"]}
            prev = run["cycles"][-1] if run["cycles"] else None
            if prev is not None:
                d_all = entry["exam_full_acc"] - prev["exam_full_acc"]
                d_mod = {k: round(entry["exam_per_mod"].get(k, 0) - prev["exam_per_mod"].get(k, 0), 4) for k in S.LABEL}
                entry["delta_overall"] = round(d_all, 4); entry["delta_mod"] = d_mod
                anomaly = None
                if abs(d_all) >= 0.10: anomaly = "good_overall" if d_all > 0 else "bad_overall"
                else:
                    for k, d in d_mod.items():
                        if abs(d) >= 0.25:
                            anomaly = ("good_" if d > 0 else "bad_") + k; break
                if anomaly:
                    entry["anomaly"] = anomaly
                    run["stopped"] = True; run["anomaly"] = anomaly
                    res["stopped"] = True; res["anomaly"] = anomaly
            run["cycles"].append(entry)
            print(f"seed {seed} cyc {cyc} exam {e_full[1]} off {e_off[1]} per {e_full[2]} mem {m.mem.active_neurons()}" + (f" ANOMALY {run['anomaly']}" if run["anomaly"] else ""), flush=True)
            if run["stopped"]: break
        res["runs"].append(run)
        if run["stopped"]: break  # 全局停：任一 seed 大异常，后续 seed 也不跑
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"stopped": res["stopped"], "anomaly": res["anomaly"],
                                "completed_cycles": [{ "seed": r["seed"], "cycles": len(r["cycles"]), "stopped": r["stopped"] } for r in res["runs"]]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
