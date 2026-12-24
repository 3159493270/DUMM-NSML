# -*- coding: utf-8 -*-
"""L1h：长文本（book_analects）预训练 + 短答动态纠错；toy，非 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); EXT = os.path.join(ROOT, "教材", "扩展", "v2")
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, greedy, norm, OUT_V, D, LAYERS, HEADS, FF, MAXLEN, collate

OUT_R = os.path.join(HERE, "asst_school_L1h_results.json")
TEACH = os.path.join(ROOT, "教材")
LR = 5e-4; PRETRAIN_STEPS = 300; WARMUP = 300; CORRECT_STEPS = 6; CORRECT_ATTEMPTS = 2; CONSOLIDATE = 30
SEEDS = [20261221, 20261222, 20261223]


def load_curriculum():
    d = json.load(open(os.path.join(TEACH, "qa_短答训练.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["q"]), "answer": norm(x["a"])} for x in d["items"]]


def load_probes():
    d = json.load(open(os.path.join(TEACH, "qa_probe.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["q"]), "answer": norm(x["a"])} for x in d["questions"]]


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


def train_steps(m, opt, pool, steps, rng, device, batch=8):
    m.train(); losses = []
    for _ in range(steps):
        batch_items = [rng.choice(pool) for _ in range(batch)]
        X, Y, M = collate(vocab, batch_items); X = X.to(device); Y = Y.to(device); M = M.to(device)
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


def main():
    global vocab, inv, V
    curriculum = load_curriculum(); probes = load_probes(); holdout = load_holdout()
    # 扩展词表：L0 + book_analects 全部字符（≤512）
    l0 = json.load(open(OUT_V, encoding="utf-8"))["vocab"]
    vocab = dict(l0); extras = set()
    text = json.load(open(os.path.join(EXT, "text_cards.json"), encoding="utf-8"))["cards"]
    book_chars = set("".join(c["text"] for c in text))
    for ch in book_chars:
        if ch not in vocab: extras.add(ch)
    nxt = 326
    for ch in sorted(extras):
        if nxt >= 512: raise RuntimeError("too many book extras for V=512")
        vocab[ch] = nxt; nxt += 1
    # 再加 curriculum/probe/holdout 字符（若还有）
    for it in curriculum + probes + holdout:
        for ch in it["prompt"] + it["answer"]:
            if ch not in vocab:
                if nxt >= 512: raise RuntimeError("vocab overflow")
                vocab[ch] = nxt; nxt += 1
    inv = {int(v): k for k, v in vocab.items()}; V = 512
    text_train = [c for c in text if c["split"] == "train"]; text_dev = [c for c in text if c["split"] == "dev"]
    # 定长 LM 数据：128 chars + BOS
    def lm_tensor(cards):
        arr = []
        for c in cards:
            ids = [1] + [vocab.get(ch, 0) for ch in c["text"][:128]]
            if len(ids) < 129: ids += [0] * (129 - len(ids))
            arr.append(ids)
        return torch.tensor(arr, dtype=torch.long)
    Ttr = lm_tensor(text_train); Tdv = lm_tensor(text_dev)
    print("V", V, "extras", len(extras), "text_train", len(text_train), "text_dev", len(text_dev), "curriculum", len(curriculum), flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1h book_analects pretrain + short-answer dynamic correction; frozen holdout 18; toy; NOT AGI/LLM",
           "pre_registration": "L1h-小说预训练加动态纠错-pre-registration-20261221.md", "device": str(device), "params": params,
           "vocab": V, "extras": len(extras), "pretrain_steps": PRETRAIN_STEPS, "warmup_steps": WARMUP, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time()
        # 长文本 next-char 预训练（无 mask，全 128 位置）
        ploss = []
        for step in range(PRETRAIN_STEPS):
            idx = torch.randint(0, len(Ttr), (8,))
            x = Ttr[idx, :-1].to(device); y = Ttr[idx, 1:].to(device)
            loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); ploss.append(float(loss.detach().cpu()))
        # dev CE
        with torch.no_grad():
            dloss = []
            for i in range(0, len(Tdv), 8):
                x = Tdv[i:i + 8, :-1].to(device); y = Tdv[i:i + 8, 1:].to(device)
                dloss.append(float(F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).detach().cpu()))
        lm_dev = round(sum(dloss) / len(dloss), 4)
        wl = train_steps(m, opt, curriculum, WARMUP, rng, device)
        corr_buffer = []
        log1, corr_buffer, c1 = teach_round(m, opt, probes, corr_buffer, curriculum, rng, device)
        log2, corr_buffer, c2 = teach_round(m, opt, probes, corr_buffer, curriculum, rng, device)
        probe_rows = []
        for it in probes:
            p, ok = ask(m, it, device); probe_rows.append({"id": it["id"], "ok": bool(ok), "got": p})
        probe_final = round(sum(r["ok"] for r in probe_rows) / len(probe_rows), 4)
        cur_rows = eval_items(m, curriculum, device); hold_rows = eval_items(m, holdout, device)
        cur_exact = round(sum(r["exact"] for r in cur_rows) / len(cur_rows), 4)
        hold_must = round(sum(r.get("must_ok", False) for r in hold_rows) / len(hold_rows), 4)
        hold_exact = round(sum(r["exact"] for r in hold_rows) / len(hold_rows), 4)
        passed = bool(cur_exact >= 0.90 and hold_must >= 0.70 and probe_final >= 0.70)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "pretrain_loss_last": round(ploss[-1], 4),
               "lm_dev_ce": lm_dev, "warmup_loss": wl,
               "probe_first_ok_round1": round(sum(r["first_ok"] for r in log1) / len(log1), 4),
               "probe_after_correction_round1": round(sum(r["final_ok"] for r in log1) / len(log1), 4),
               "probe_after_teach_round2": round(sum(r["final_ok"] for r in log2) / len(log2), 4),
               "probe_final": probe_final, "curriculum_exact": cur_exact, "holdout_must": hold_must, "holdout_exact": hold_exact,
               "passed_seed": passed, "holdout_details": hold_rows}
        res["runs"].append(run)
        print("SEED_DONE", seed, {k: run[k] for k in ("lm_dev_ce", "probe_first_ok_round1", "probe_after_teach_round2",
              "probe_final", "curriculum_exact", "holdout_must", "holdout_exact", "passed_seed", "elapsed_s")}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_lm_dev_ce"] = round(sum(r["lm_dev_ce"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_probe_final"] = round(sum(r["probe_final"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_curriculum_exact"] = round(sum(r["curriculum_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_lm_dev_ce", "mean_probe_final", "mean_curriculum_exact",
          "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
