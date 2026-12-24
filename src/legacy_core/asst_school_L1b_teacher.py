# -*- coding: utf-8 -*-
"""L1b 动态纠错教学法（慢教）：短答课程 + 答错即纠错 + 回放；留出 18 条只在最后评测一次。
预注册：L1b-动态教学法-pre-registration-20261221.md；不是 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, enc, make_seq, collate, greedy, norm, OUT_V, MAXLEN, D, LAYERS, HEADS, FF

OUT_R = os.path.join(HERE, "asst_school_L1b_results.json")
OUT_H = os.path.join(HERE, "asst_school_L1b_holdout_results.json")
OUT_W = os.path.join(HERE, "asst_school_L1b_weights.pt")
TEACH = os.path.join(ROOT, "教材")
BATCH = 8; LR = 5e-4; WARMUP = 120; CORRECT_STEPS = 6; CORRECT_ATTEMPTS = 2
SEEDS = [20261221, 20261222, 20261223]


def load_curriculum():
    d = json.load(open(os.path.join(TEACH, "qa_短答训练.json"), encoding="utf-8"))
    return [{"id": x["id"], "stage": x["stage"], "kind": "curriculum",
             "prompt": norm(x["q"]), "answer": norm(x["a"])} for x in d["items"]]


def load_holdout():
    d = json.load(open(os.path.join(TEACH, "qa_留出.json"), encoding="utf-8"))
    return [{"id": x["id"], "stage": -1, "kind": "holdout", "prompt": norm(x["q"]), "answer": norm(x["a"]),
             "must_contain": x.get("must_contain", [])} for x in d["questions"]]


def train_steps(m, opt, items, steps, rng, device):
    m.train(); losses = []
    for _ in range(steps):
        batch = [rng.choice(items) for _ in range(BATCH)]
        X, Y, M = collate(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach().cpu()))
    return round(sum(losses) / max(1, len(losses)), 4)


def ask(m, item, device):
    pred = greedy(m, vocab, inv, item["prompt"], device, max_new=80)
    return pred, pred.strip() == item["answer"].strip()


def eval_items(m, items, device):
    rows = []
    for it in items:
        pred = greedy(m, vocab, inv, it["prompt"], device, max_new=160)
        r = {"id": it["id"], "prompt": it["prompt"], "want": it["answer"], "got": pred,
             "exact": pred.strip() == it["answer"].strip()}
        if it.get("must_contain"):
            r["must_contain"] = it["must_contain"]
            r["must_ok"] = all(c in pred for c in it["must_contain"])
        rows.append(r)
    return rows


def main():
    global vocab, inv, V
    curriculum = load_curriculum(); holdout = load_holdout()
    vocab = json.load(open(OUT_V, encoding="utf-8"))["vocab"]; inv = {int(v): k for k, v in vocab.items()}; V = len(vocab)
    oov_c = sorted({c for x in curriculum for c in x["prompt"] + x["answer"] if c not in vocab})
    oov_h = sorted({c for x in holdout for c in x["prompt"] + x["answer"] if c not in vocab})
    dup = sorted({x["prompt"] for x in curriculum} & {x["prompt"] for x in holdout})
    print("V", V, "curriculum", len(curriculum), "holdout", len(holdout), "oov_c", oov_c, "oov_h", oov_h, "dup", dup, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1b dynamic correction teaching: short-answer curriculum + error-driven corrections + replay; holdout frozen 18 only final; toy; not AGI/LLM",
           "pre_registration": "L1b-动态教学法-pre-registration-20261221.md",
           "device": str(device), "params": params, "vocab": V, "curriculum_n": len(curriculum), "holdout_n": len(holdout),
           "oov_curriculum": oov_c, "oov_holdout": oov_h, "duplicate_prompts": dup,
           "warmup_steps_per_stage": WARMUP, "correct_steps": CORRECT_STEPS, "correct_attempts": CORRECT_ATTEMPTS,
           "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
        t0 = time.time(); seen = []; stage_log = []
        for stage in range(4):
            new = [x for x in curriculum if x["stage"] == stage]; seen += new
            wl = train_steps(m, opt, seen, WARMUP, rng, device)
            drill = []
            for it in new:
                pred0, ok0 = ask(m, it, device)
                rec = {"id": it["id"], "prompt": it["prompt"], "want": it["answer"], "first_got": pred0,
                       "first_ok": bool(ok0), "corrections": 0, "final_ok": bool(ok0), "final_got": pred0}
                if not ok0:
                    corr = [it]
                    for att in range(1, CORRECT_ATTEMPTS + 1):
                        # 纠错训练：4 条课程回放 + 4 条纠错样本（当前条重复以形成 mini-batch）
                        train_pool = seen + corr * 3
                        train_steps(m, opt, train_pool, CORRECT_STEPS, rng, device)
                        pred1, ok1 = ask(m, it, device)
                        rec["corrections"] = att; rec["final_got"] = pred1; rec["final_ok"] = bool(ok1)
                        if ok1: break
                drill.append(rec)
            so = sum(1 for r in drill if r["final_ok"]); n = len(drill)
            stage_log.append({"stage": stage, "n": n, "correct_after_drill": so, "warmup_loss": wl, "drill": drill})
            print("seed", seed, "stage", stage, "drill", so, "/", n, "warmup_loss", wl, flush=True)
        cur_rows = eval_items(m, curriculum, device)
        hold_rows = eval_items(m, holdout, device)
        cur_exact = round(sum(r["exact"] for r in cur_rows) / len(cur_rows), 4)
        hold_must = round(sum(r.get("must_ok", False) for r in hold_rows) / len(hold_rows), 4)
        hold_exact = round(sum(r["exact"] for r in hold_rows) / len(hold_rows), 4)
        passed = bool(cur_exact >= 0.90 and hold_must >= 0.70)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "stages": stage_log,
               "curriculum_exact": cur_exact, "holdout_must": hold_must, "holdout_exact": hold_exact,
               "passed_seed": passed,
               "curriculum_wrong": [r for r in cur_rows if not r["exact"]],
               "holdout_details": hold_rows}
        res["runs"].append(run)
        print("SEED_DONE", seed, {k: run[k] for k in ("curriculum_exact", "holdout_must", "holdout_exact", "passed_seed", "elapsed_s")}, flush=True)
        if seed == SEEDS[-1]:
            torch.save({"state_dict": m.state_dict(), "V": V, "D": D, "LAYERS": LAYERS, "HEADS": HEADS,
                        "FF": FF, "MAXLEN": MAXLEN, "vocab": vocab, "seed": seed}, OUT_W)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_curriculum_exact"] = round(sum(r["curriculum_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump({"note": "L1b holdout details per seed", "runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "details": r["holdout_details"]} for r in res["runs"]]},
              open(OUT_H, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_curriculum_exact", "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
