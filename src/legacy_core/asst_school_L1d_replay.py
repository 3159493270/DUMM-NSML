# -*- coding: utf-8 -*-
"""L1d：纠错回放池 + 间隔复习（验证 L1c 的纠错后遗忘是否被 replay 修复）。
预注册：L1d-回放防忘-pre-registration-20261221.md；toy，不是 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, greedy, norm, OUT_V, D, LAYERS, HEADS, FF, MAXLEN

OUT_R = os.path.join(HERE, "asst_school_L1d_results.json")
OUT_H = os.path.join(HERE, "asst_school_L1d_holdout_results.json")
OUT_W = os.path.join(HERE, "asst_school_L1d_weights.pt")
TEACH = os.path.join(ROOT, "教材")
BATCH = 8; LR = 5e-4; WARMUP = 300; CORRECT_STEPS = 6; CORRECT_ATTEMPTS = 2; CONSOLIDATE = 30
SEEDS = [20261221, 20261222, 20261223]


def load_list(fname, key):
    d = json.load(open(os.path.join(TEACH, fname), encoding="utf-8"))
    return [{"id": x.get("id", ""), "prompt": norm(x["q"]), "answer": norm(x["a"]),
             "must_contain": x.get("must_contain", [])} for x in d[key]]


def ask(m, it, device, max_new=80):
    pred = greedy(m, vocab, inv, it["prompt"], device, max_new=max_new)
    return pred, pred.strip() == it["answer"].strip()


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
        # 复用 L1 collate（需要全局 vocab）
        from asst_school_L1 import collate
        X, Y, M = collate(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
    return round(sum(losses) / max(1, len(losses)), 4)


def teach_round(m, opt, probes, corr_buffer, rng, device):
    log = []
    for it in probes:
        pred0, ok0 = ask(m, it, device)
        rec = {"id": it["id"], "prompt": it["prompt"], "want": it["answer"], "first_got": pred0,
               "first_ok": bool(ok0), "corrections": 0, "final_ok": bool(ok0), "final_got": pred0}
        if not ok0:
            # 登记到回放池（按 id 去重，更新为最新）
            corr_buffer = [x for x in corr_buffer if x["id"] != it["id"]] + [it]
            for att in range(1, CORRECT_ATTEMPTS + 1):
                pool = curriculum + corr_buffer * 2
                train_steps(m, opt, pool, CORRECT_STEPS, rng, device)
                pred1, ok1 = ask(m, it, device)
                rec["corrections"] = att; rec["final_got"] = pred1; rec["final_ok"] = bool(ok1)
                if ok1: break
        log.append(rec)
    # 巩固
    pool = curriculum + corr_buffer * 2
    cl = train_steps(m, opt, pool, CONSOLIDATE, rng, device)
    return log, corr_buffer, cl


def main():
    global vocab, inv, V, curriculum
    curriculum = load_list("qa_短答训练.json", "items")
    probes = load_list("qa_probe.json", "questions")
    holdout = load_list("qa_留出.json", "questions")
    vocab = json.load(open(OUT_V, encoding="utf-8"))["vocab"]; inv = {int(v): k for k, v in vocab.items()}; V = len(vocab)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1d replay buffer + spaced review; 42 curriculum + 24 probes + frozen 18 holdout; toy; NOT AGI/LLM",
           "pre_registration": "L1d-回放防忘-pre-registration-20261221.md", "device": str(device), "params": params,
           "vocab": V, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time()
        wl = train_steps(m, opt, curriculum, WARMUP, rng, device)
        corr_buffer = []
        round_logs = []
        # 轮 1（纠错）+ 巩固
        log1, corr_buffer, c1 = teach_round(m, opt, probes, corr_buffer, rng, device)
        probe1 = round(sum(r["final_ok"] for r in log1) / len(log1), 4)
        # 轮 2（间隔复习）
        log2, corr_buffer, c2 = teach_round(m, opt, probes, corr_buffer, rng, device)
        probe2_after_teach = round(sum(r["final_ok"] for r in log2) / len(log2), 4)
        # 巩固后再问全部 probe
        probe_final_rows = []
        for it in probes:
            p, ok = ask(m, it, device); probe_final_rows.append({"id": it["id"], "ok": bool(ok), "got": p})
        probe_final = round(sum(r["ok"] for r in probe_final_rows) / len(probe_final_rows), 4)
        cur_rows = eval_items(m, curriculum, device)
        hold_rows = eval_items(m, holdout, device)
        cur_exact = round(sum(r["exact"] for r in cur_rows) / len(cur_rows), 4)
        hold_must = round(sum(r.get("must_ok", False) for r in hold_rows) / len(hold_rows), 4)
        hold_exact = round(sum(r["exact"] for r in hold_rows) / len(hold_rows), 4)
        passed = bool(cur_exact >= 0.90 and hold_must >= 0.70 and probe_final >= 0.70)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "warmup_loss": wl,
               "probe_first_ok_round1": round(sum(r["first_ok"] for r in log1) / len(log1), 4),
               "probe_after_correction_round1": probe1, "round1_log": log1,
               "probe_after_teach_round2": probe2_after_teach, "round2_log": log2,
               "probe_after_review": probe_final, "probe_final_rows": probe_final_rows,
               "correction_buffer_ids": [x["id"] for x in corr_buffer],
               "consolidate_loss_1": c1, "consolidate_loss_2": c2,
               "curriculum_exact": cur_exact, "holdout_must": hold_must, "holdout_exact": hold_exact,
               "passed_seed": passed, "holdout_details": hold_rows}
        res["runs"].append(run)
        print("SEED_DONE", seed, {k: run[k] for k in ("warmup_loss", "probe_first_ok_round1", "probe_after_correction_round1",
              "probe_after_teach_round2", "probe_after_review", "curriculum_exact", "holdout_must", "holdout_exact", "passed_seed", "elapsed_s")}, flush=True)
        if seed == SEEDS[-1]:
            torch.save({"state_dict": m.state_dict(), "V": V, "D": D, "LAYERS": LAYERS, "HEADS": HEADS,
                        "FF": FF, "MAXLEN": MAXLEN, "vocab": vocab, "seed": seed}, OUT_W)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_curriculum_exact"] = round(sum(r["curriculum_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_probe_after_review"] = round(sum(r["probe_after_review"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump({"note": "L1d holdout details per seed", "runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "details": r["holdout_details"]} for r in res["runs"]]},
              open(OUT_H, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_probe_after_review", "mean_curriculum_exact",
          "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
