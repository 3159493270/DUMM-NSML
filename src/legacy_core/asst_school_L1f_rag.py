# -*- coding: utf-8 -*-
"""L1f：检索增强 L1（字符二元组检索 top-1 资料 + 6.8M L1 生成；非纯参数泛化）。
预注册：L1f-检索增强-pre-registration-20261221.md；toy，不是 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, greedy, norm, OUT_V, D, LAYERS, HEADS, FF, MAXLEN, collate

OUT_R = os.path.join(HERE, "asst_school_L1f_results.json")
OUT_H = os.path.join(HERE, "asst_school_L1f_holdout_results.json")
TEACH = os.path.join(ROOT, "教材")
BATCH = 8; LR = 5e-4; STEPS = 300
SEEDS = [20261221, 20261222, 20261223]


def load_para():
    d = json.load(open(os.path.join(TEACH, "qa_paraphrase_train.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["prompt"]), "answer": norm(x["answer"])} for x in d["items"]]


def load_holdout():
    d = json.load(open(os.path.join(TEACH, "qa_留出.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": norm(x["q"]), "answer": norm(x["a"]), "must_contain": x.get("must_contain", [])} for x in d["questions"]]


def bigrams(s):
    s = "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
    return {s[i:i + 2] for i in range(max(0, len(s) - 1))}


def retrieve(q, kb):
    qg = bigrams(q); best = None; best_score = -1.0
    for x in kb:
        g = bigrams(x["prompt"]); u = len(qg | g); sc = len(qg & g) / u if u else 0.0
        if sc > best_score: best_score = sc; best = x
    return best, best_score


def rag_prompt(q, context):
    return "问：" + q + " 资料：" + context + " 答："


def build_vocab(para, holdout):
    l0 = json.load(open(OUT_V, encoding="utf-8"))["vocab"]
    vocab = dict(l0); extras = set()
    kb = para
    for qa in (para, holdout):
        for x in qa:
            ctx = retrieve(x["prompt"], kb)[0]["answer"]
            s = rag_prompt(x["prompt"], ctx) + x["answer"]
            extras |= {c for c in s if c not in vocab}
    nxt = 326
    for c in sorted(extras):
        if nxt >= 384: raise RuntimeError("too many extras for V=512 special room")
        vocab[c] = nxt; nxt += 1
    return vocab, sorted(extras)


def eval_items(m, items, kb, device):
    rows = []
    for it in items:
        best, sc = retrieve(it["prompt"], kb)
        prompt = rag_prompt(it["prompt"], best["answer"])
        pred = greedy(m, vocab, inv, prompt, device, max_new=120)
        r = {"id": it["id"], "prompt": it["prompt"], "retrieved_from": best["id"], "retrieved_answer": best["answer"],
             "retrieval_score": round(sc, 3), "want": it["answer"], "got": pred,
             "exact": pred.strip() == it["answer"].strip()}
        if it.get("must_contain"):
            r["must_contain"] = it["must_contain"]; r["must_ok"] = all(c in pred for c in it["must_contain"])
        rows.append(r)
    return rows


def train_steps(m, opt, data, steps, rng, device):
    m.train(); losses = []
    for _ in range(steps):
        batch = [rng.choice(data) for _ in range(BATCH)]
        xs, ys, ms = [], [], []
        for it in batch:
            best, _ = retrieve(it["prompt"], kb)
            seq, plen = make_seq(vocab, rag_prompt(it["prompt"], best["answer"]), it["answer"])
            x = seq[:-1]; y = seq[1:]; mask = [0] * len(x)
            for i in range(plen - 1, len(x)): mask[i] = 1
            xs.append(x); ys.append(y); ms.append(mask)
        L = max(len(x) for x in xs)
        X = torch.full((len(xs), L), 0, dtype=torch.long); Y = torch.full((len(xs), L), 0, dtype=torch.long)
        M = torch.zeros((len(xs), L), dtype=torch.float32)
        for i, (x, y, mk) in enumerate(zip(xs, ys, ms)):
            X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(mk)] = torch.tensor(mk)
        X = X.to(device); Y = Y.to(device); M = M.to(device)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
    return round(sum(losses) / max(1, len(losses)), 4)


def main():
    global vocab, inv, V, kb, make_seq
    para = load_para(); holdout = load_holdout(); kb = para
    vocab, extras = build_vocab(para, holdout)
    from asst_school_L1 import make_seq as _make_seq
    make_seq = _make_seq
    inv = {int(v): k for k, v in vocab.items()}; V = len(vocab)
    # 基线：检索答案在留出上的 must
    base_rows = []
    for h in holdout:
        best, sc = retrieve(h["prompt"], kb)
        base_rows.append({"id": h["id"], "retrieved_from": best["id"], "answer": best["answer"],
                          "must_ok": all(c in best["answer"] for c in h["must_contain"])})
    base_must = round(sum(r["must_ok"] for r in base_rows) / len(base_rows), 4)
    print("V", V, "extras", len(extras), "train", len(para), "holdout", len(holdout), "retrieval_baseline_must", base_must, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1f retrieval-augmented L1 (char-bigram top-1 context + 6.8M L1); frozen holdout 18; NOT pure parametric generalization/AGI",
           "pre_registration": "L1f-检索增强-pre-registration-20261221.md", "device": str(device), "params": params,
           "vocab": V, "extras": len(extras), "retrieval_baseline_must": base_must, "retrieval_baseline_rows": base_rows,
           "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time()
        loss = train_steps(m, opt, para, STEPS, rng, device)
        rows = eval_items(m, holdout, kb, device)
        must = round(sum(r.get("must_ok", False) for r in rows) / len(rows), 4)
        ex = round(sum(r["exact"] for r in rows) / len(rows), 4)
        passed = bool(must >= 0.70)
        all_pass = all_pass and passed
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss": loss,
                            "holdout_must": must, "holdout_exact": ex, "passed_seed": passed, "holdout_details": rows})
        print("SEED_DONE", seed, {"loss": loss, "holdout_must": must, "holdout_exact": ex, "passed_seed": passed, "elapsed_s": round(time.time() - t0, 1)}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump({"note": "L1f holdout details", "runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "details": r["holdout_details"]} for r in res["runs"]]},
              open(OUT_H, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("params", "retrieval_baseline_must", "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
