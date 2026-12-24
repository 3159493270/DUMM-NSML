# -*- coding: utf-8 -*-
"""L1c：probe 驱动的动态纠错（先问没教过的新问法；答错才纠正；回到回放；冻结留出最后评）。
预注册：L1c-探针驱动纠错-pre-registration-20261221.md；不是 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, enc, make_seq, collate, greedy, norm, OUT_V, D, LAYERS, HEADS, FF, MAXLEN

OUT_R = os.path.join(HERE, "asst_school_L1c_results.json")
OUT_H = os.path.join(HERE, "asst_school_L1c_holdout_results.json")
OUT_W = os.path.join(HERE, "asst_school_L1c_weights.pt")
TEACH = os.path.join(ROOT, "教材")
BATCH = 8; LR = 5e-4; WARMUP = 300; CORRECT_STEPS = 6; CORRECT_ATTEMPTS = 2
SEEDS = [20261221, 20261222, 20261223]


def load_list(fname, key):
    d = json.load(open(os.path.join(TEACH, fname), encoding="utf-8"))
    return [{"id": x.get("id", ""), "prompt": norm(x["q"]), "answer": norm(x["a"]),
             "must_contain": x.get("must_contain", [])} for x in d[key]]


def ask(m, item, device, max_new=80):
    pred = greedy(m, vocab, inv, item["prompt"], device, max_new=max_new)
    return pred, pred.strip() == item["answer"].strip()


def eval_items(m, items, device, max_new=160):
    rows = []
    for it in items:
        pred = greedy(m, vocab, inv, it["prompt"], device, max_new=max_new)
        r = {"id": it["id"], "prompt": it["prompt"], "want": it["answer"], "got": pred,
             "exact": pred.strip() == it["answer"].strip()}
        if it.get("must_contain"):
            r["must_contain"] = it["must_contain"]; r["must_ok"] = all(c in pred for c in it["must_contain"])
        rows.append(r)
    return rows


def train_steps(m, opt, pool, steps, rng, device):
    m.train(); losses = []
    for _ in range(steps):
        batch = [rng.choice(pool) for _ in range(BATCH)]
        X, Y, M = collate(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
    return round(sum(losses) / max(1, len(losses)), 4)


def main():
    global vocab, inv, V
    curriculum = load_list("qa_短答训练.json", "items")
    probes = load_list("qa_probe.json", "questions")
    holdout = load_list("qa_留出.json", "questions")
    vocab = json.load(open(OUT_V, encoding="utf-8"))["vocab"]; inv = {int(v): k for k, v in vocab.items()}; V = len(vocab)
    oovp = sorted({c for x in probes for c in x["prompt"] + x["answer"] if c not in vocab})
    dupc = sorted({x["prompt"] for x in probes} & {x["prompt"] for x in curriculum})
    duph = sorted({x["prompt"] for x in probes} & {x["prompt"] for x in holdout})
    print("V", V, "curriculum", len(curriculum), "probe", len(probes), "holdout", len(holdout),
          "oov_probe", oovp, "dup_cur", dupc, "dup_hold", duph, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1c probe-driven dynamic correction: 42 curriculum + 24 probes (new phrasings) + frozen 18 holdout; toy; NOT AGI/LLM",
           "pre_registration": "L1c-探针驱动纠错-pre-registration-20261221.md", "device": str(device), "params": params,
           "vocab": V, "curriculum_n": len(curriculum), "probe_n": len(probes), "holdout_n": len(holdout),
           "warmup_steps": WARMUP, "correct_steps": CORRECT_STEPS, "correct_attempts": CORRECT_ATTEMPTS,
           "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
        t0 = time.time()
        wl = train_steps(m, opt, curriculum, WARMUP, rng, device)
        # probe 轮 1：先问新问法；答错才纠错
        probe_log1 = []; corrections_total = 0
        for it in probes:
            pred0, ok0 = ask(m, it, device)
            rec = {"id": it["id"], "prompt": it["prompt"], "want": it["answer"], "first_got": pred0,
                   "first_ok": bool(ok0), "corrections": 0, "final_ok": bool(ok0), "final_got": pred0}
            if not ok0:
                corr = [it]
                for att in range(1, CORRECT_ATTEMPTS + 1):
                    # 回放课程 + 当前纠错样本（重复形成 mini-batch）
                    train_steps(m, opt, curriculum + corr * 3, CORRECT_STEPS, rng, device)
                    pred1, ok1 = ask(m, it, device)
                    rec["corrections"] = att; rec["final_got"] = pred1; rec["final_ok"] = bool(ok1)
                    if ok1: break
                corrections_total += rec["corrections"]
            probe_log1.append(rec)
        # probe 轮 2：同一 24 条再问（教过的 probe，不是留出）
        probe2 = []
        for it in probes:
            pred, ok = ask(m, it, device)
            probe2.append({"id": it["id"], "prompt": it["prompt"], "ok": bool(ok), "got": pred})
        # 最后评测：课程 exact + 冻结留出 must
        cur_rows = eval_items(m, curriculum, device)
        hold_rows = eval_items(m, holdout, device)
        cur_exact = round(sum(r["exact"] for r in cur_rows) / len(cur_rows), 4)
        hold_must = round(sum(r.get("must_ok", False) for r in hold_rows) / len(hold_rows), 4)
        hold_exact = round(sum(r["exact"] for r in hold_rows) / len(hold_rows), 4)
        first_ok = round(sum(r["first_ok"] for r in probe_log1) / len(probe_log1), 4)
        after_corr_ok = round(sum(r["final_ok"] for r in probe_log1) / len(probe_log1), 4)
        probe2_ok = round(sum(r["ok"] for r in probe2) / len(probe2), 4)
        passed = bool(cur_exact >= 0.90 and hold_must >= 0.70)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "warmup_loss": wl,
               "probe_first_ok": first_ok, "probe_after_correction_ok": after_corr_ok,
               "probe_corrections_total": int(corrections_total), "probe_round2_ok": probe2_ok,
               "curriculum_exact": cur_exact, "holdout_must": hold_must, "holdout_exact": hold_exact,
               "passed_seed": passed, "probe_log": probe_log1, "probe_round2": probe2,
               "holdout_details": hold_rows}
        res["runs"].append(run)
        print("SEED_DONE", seed, {k: run[k] for k in ("warmup_loss", "probe_first_ok", "probe_after_correction_ok",
              "probe_corrections_total", "probe_round2_ok", "curriculum_exact", "holdout_must", "holdout_exact", "passed_seed", "elapsed_s")}, flush=True)
        if seed == SEEDS[-1]:
            torch.save({"state_dict": m.state_dict(), "V": V, "D": D, "LAYERS": LAYERS, "HEADS": HEADS,
                        "FF": FF, "MAXLEN": MAXLEN, "vocab": vocab, "seed": seed}, OUT_W)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_curriculum_exact"] = round(sum(r["curriculum_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_probe_first_ok"] = round(sum(r["probe_first_ok"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_probe_after_correction_ok"] = round(sum(r["probe_after_correction_ok"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump({"note": "L1c holdout details per seed", "runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "details": r["holdout_details"]} for r in res["runs"]]},
              open(OUT_H, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_probe_first_ok", "mean_probe_after_correction_ok",
          "mean_curriculum_exact", "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
