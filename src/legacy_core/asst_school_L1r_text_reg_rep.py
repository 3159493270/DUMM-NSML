# -*- coding: utf-8 -*-
"""L1e：增强问法训练 + 回放纠错；含字符二元组最近邻检索强对照。toy，非 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, greedy, norm, OUT_V, D, LAYERS, HEADS, FF, MAXLEN, collate

OUT_R = os.path.join(HERE, "asst_school_L1r_rep_results.json")
OUT_H = os.path.join(HERE, "asst_school_L1r_rep_holdout_results.json")
TEACH = os.path.join(ROOT, "教材")
BATCH = 8; LR = 5e-4; WARMUP = 300; CORRECT_STEPS = 6; CORRECT_ATTEMPTS = 2; CONSOLIDATE = 30; DROP = 0.15; WD = 1e-2
SEEDS = [20261224, 20261225, 20261226]


def make_model(V):
    m = SchoolL1GPT(V)
    for layer in m.layers:
        layer.dropout1.p = DROP; layer.dropout2.p = DROP; layer.self_attn.dropout = DROP
    return m


def load_curriculum():
    d = json.load(open(os.path.join(TEACH, "qa_短答训练.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["q"]), "answer": norm(x["a"]), "kind": "curriculum"} for x in d["items"]]


def load_para():
    d = json.load(open(os.path.join(TEACH, "qa_paraphrase_train.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["prompt"]), "answer": norm(x["answer"]), "kind": "para"} for x in d["items"]]


def load_probes():
    d = json.load(open(os.path.join(TEACH, "qa_probe.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["q"]), "answer": norm(x["a"]), "kind": "probe"} for x in d["questions"]]


def load_holdout():
    d = json.load(open(os.path.join(TEACH, "qa_留出.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["q"]), "answer": norm(x["a"]), "must_contain": x.get("must_contain", [])} for x in d["questions"]]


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
        X, Y, M = collate(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
    return round(sum(losses) / max(1, len(losses)), 4)


def teach_round(m, opt, probes, corr_buffer, para, rng, device):
    log = []
    for it in probes:
        pred0, ok0 = ask(m, it, device)
        rec = {"id": it["id"], "prompt": it["prompt"], "want": it["answer"], "first_got": pred0,
               "first_ok": bool(ok0), "corrections": 0, "final_ok": bool(ok0), "final_got": pred0}
        if not ok0:
            corr_buffer = [x for x in corr_buffer if x["id"] != it["id"]] + [it]
            for att in range(1, CORRECT_ATTEMPTS + 1):
                train_steps(m, opt, para + corr_buffer * 2, CORRECT_STEPS, rng, device)
                pred1, ok1 = ask(m, it, device)
                rec["corrections"] = att; rec["final_got"] = pred1; rec["final_ok"] = bool(ok1)
                if ok1: break
        log.append(rec)
    cl = train_steps(m, opt, para + corr_buffer * 2, CONSOLIDATE, rng, device)
    return log, corr_buffer, cl


def bigrams(s):
    s = "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
    return {s[i:i + 2] for i in range(max(0, len(s) - 1))}


def retrieval_baseline(train_items, holdout):
    rows = []
    train_grams = [(x, bigrams(x["prompt"])) for x in train_items]
    for h in holdout:
        hg = bigrams(h["prompt"]); best = None; best_score = -1.0
        for x, g in train_grams:
            u = len(hg | g); sc = len(hg & g) / u if u else 0.0
            if sc > best_score: best_score = sc; best = x
        pred = best["answer"]
        rows.append({"id": h["id"], "prompt": h["prompt"], "got": pred, "score": round(best_score, 3),
                     "must_ok": all(c in pred for c in h["must_contain"])})
    return round(sum(r["must_ok"] for r in rows) / len(rows), 4), rows


def main():
    global vocab, inv, V
    curriculum = load_curriculum(); para = load_para(); probes = load_probes(); holdout = load_holdout()
    vocab = json.load(open(OUT_V, encoding="utf-8"))["vocab"]; inv = {int(v): k for k, v in vocab.items()}; V = len(vocab)
    base_must, base_rows = retrieval_baseline(para, holdout)
    print("para", len(para), "probes", len(probes), "holdout", len(holdout), "retrieval_baseline_holdout_must", base_must, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = make_model(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1r replication seeds 20261224/25/26; text short-answer + dropout .15 / AdamW wd .01; frozen holdout 18; retrieval baseline; toy; NOT AGI/LLM",
           "pre_registration": "L1r-复现-pre-registration-20261221.md", "device": str(device), "params": params,
           "vocab": V, "para_n": len(para), "probe_n": len(probes), "holdout_n": len(holdout),
           "retrieval_baseline_holdout_must": base_must, "retrieval_baseline_rows": base_rows,
           "warmup_steps": WARMUP, "correct_steps": CORRECT_STEPS, "consolidate_steps": CONSOLIDATE, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = make_model(V).to(device); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); t0 = time.time()
        wl = train_steps(m, opt, para, WARMUP, rng, device)
        corr_buffer = []
        log1, corr_buffer, c1 = teach_round(m, opt, probes, corr_buffer, para, rng, device)
        log2, corr_buffer, c2 = teach_round(m, opt, probes, corr_buffer, para, rng, device)
        probe_final_rows = []
        for it in probes:
            p, ok = ask(m, it, device); probe_final_rows.append({"id": it["id"], "ok": bool(ok), "got": p})
        probe_final = round(sum(r["ok"] for r in probe_final_rows) / len(probe_final_rows), 4)
        cur_rows = eval_items(m, curriculum, device)
        hold_rows = eval_items(m, holdout, device)
        cur_exact = round(sum(r["exact"] for r in cur_rows) / len(cur_rows), 4)
        hold_must = round(sum(r.get("must_ok", False) for r in hold_rows) / len(hold_rows), 4)
        hold_exact = round(sum(r["exact"] for r in hold_rows) / len(hold_rows), 4)
        passed = bool(cur_exact >= 0.90 and hold_must >= 0.60 and probe_final >= 0.70)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "warmup_loss": wl,
               "probe_first_ok_round1": round(sum(r["first_ok"] for r in log1) / len(log1), 4),
               "probe_after_correction_round1": round(sum(r["final_ok"] for r in log1) / len(log1), 4),
               "probe_after_teach_round2": round(sum(r["final_ok"] for r in log2) / len(log2), 4),
               "probe_after_review": probe_final, "probe_final_rows": probe_final_rows,
               "round1_log": log1, "round2_log": log2, "correction_buffer_ids": [x["id"] for x in corr_buffer],
               "consolidate_loss_1": c1, "consolidate_loss_2": c2,
               "curriculum_exact": cur_exact, "holdout_must": hold_must, "holdout_exact": hold_exact,
               "passed_seed": passed, "holdout_details": hold_rows}
        res["runs"].append(run)
        print("SEED_DONE", seed, {k: run[k] for k in ("warmup_loss", "probe_first_ok_round1", "probe_after_correction_round1",
              "probe_after_teach_round2", "probe_after_review", "curriculum_exact", "holdout_must", "holdout_exact", "passed_seed", "elapsed_s")}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_curriculum_exact"] = round(sum(r["curriculum_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_probe_after_review"] = round(sum(r["probe_after_review"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump({"note": "L1e holdout details per seed", "runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "details": r["holdout_details"]} for r in res["runs"]]},
              open(OUT_H, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("params", "retrieval_baseline_holdout_must", "mean_probe_after_review",
          "mean_curriculum_exact", "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
