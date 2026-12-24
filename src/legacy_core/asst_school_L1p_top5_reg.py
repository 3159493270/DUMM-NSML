# -*- coding: utf-8 -*-
"""L1n：top-5 多上下文纯拷贝 RAG（KB v2 + 新留出 v2）；toy，检索+拷贝线。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import asst_school_L1f_rag as F1
import asst_school_L1m_kb2 as KB2
from asst_school_L1 import make_seq, greedy

OUT_R = os.path.join(HERE, "asst_school_L1p_results.json")
STEPS = 1000; BATCH = 8; LR = 5e-4; TOPK = 5; CTX_MAX = 180; DROP = 0.15; WD = 1e-2
SEEDS = [20261221, 20261222, 20261223]


def make_model(V):
    m = F1.SchoolL1GPT(V)
    for layer in m.layers:
        layer.dropout1.p = DROP; layer.dropout2.p = DROP; layer.self_attn.dropout = DROP
    return m


def topk_answers(q, kb, k=TOPK):
    qg = F1.bigrams(q) if hasattr(F1, "bigrams") else None
    # 用与 F1.retrieve 相同的 bigram 权重
    def bg(s):
        s = "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
        return {s[i:i + 2] for i in range(max(0, len(s) - 1))}
    qg = bg(q); rows = []
    for x in kb:
        g = bg(x["prompt"]); u = len(qg | g); rows.append((len(qg & g) / u if u else 0.0, x))
    rows.sort(key=lambda z: -z[0])
    return [x["answer"] for _, x in rows[:k]]


def context(q, kb):
    # 技术限制：模型 MAXLEN=512；资料最多 350 字符（否则序列超长）
    return ("；".join(topk_answers(q, kb, TOPK)))[:CTX_MAX]


def eval_new(m, vocab, inv, hold, kb, device):
    rows = []
    for h in hold:
        ctx = context(h["prompt"], kb)
        prompt = F1.rag_prompt(h["prompt"], ctx)
        pred = greedy(m, vocab, inv, prompt, device, max_new=300)
        r = {"id": h["id"], "prompt": h["prompt"], "context_len": len(ctx), "got": pred,
             "exact": pred.strip() == h["answer"].strip(),
             "must_ok": all(c in pred for c in h["must_contain"])}
        rows.append(r)
    return rows


def main():
    kb = KB2.load_kb2(); hold = KB2.load_holdout2()
    vocab, extras = F1.build_vocab(kb, hold)
    F1.vocab = vocab; F1.inv = {int(v): k for k, v in vocab.items()}; F1.V = len(vocab); F1.kb = kb
    inv = F1.inv; V = F1.V; answers = list({x["answer"] for x in kb})
    base = round(sum(all(c in context(h["prompt"], kb) for c in h["must_contain"]) for h in hold) / len(hold), 4)
    print("KB", len(kb), "V", V, "holdout_v2", len(hold), "top5_retrieval_baseline", base, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = make_model(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1p top-5 pure-copy RAG + dropout .15 + AdamW wd .01; KB v2, new holdout v2; ceiling=top5 retrieval baseline; toy; NOT parametric memory/AGI",
           "pre_registration": "L1p-top5正则拷贝RAG-pre-registration-20261221.md", "device": str(device), "params": params,
           "KB_n": len(kb), "vocab": V, "holdout_n": len(hold), "top5_retrieval_baseline": base, "topk": TOPK,
           "steps": STEPS, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = make_model(V).to(device); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); t0 = time.time(); losses = []
        for step in range(STEPS):
            xs, ys, ms = [], [], []
            for _ in range(BATCH):
                it = rng.choice(kb); ctx = ("；".join(rng.choice(answers) for _ in range(TOPK)))[:CTX_MAX]
                seq, plen = make_seq(vocab, F1.rag_prompt(it["prompt"], ctx), ctx)
                x = seq[:-1]; y = seq[1:]; mk = [0] * len(x)
                for i in range(plen - 1, len(x)): mk[i] = 1
                xs.append(x); ys.append(y); ms.append(mk)
            L = max(len(x) for x in xs)
            X = torch.full((len(xs), L), 0, dtype=torch.long); Y = torch.full((len(xs), L), 0, dtype=torch.long)
            M = torch.zeros((len(xs), L), dtype=torch.float32)
            for i, (x, y, mk) in enumerate(zip(xs, ys, ms)):
                X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(mk)] = torch.tensor(mk)
            X = X.to(device); Y = Y.to(device); M = M.to(device)
            logits = m(X); sel = M.reshape(-1) > 0
            loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        rows = eval_new(m, vocab, inv, hold, kb, device)
        must = round(sum(r["must_ok"] for r in rows) / len(rows), 4); ex = round(sum(r["exact"] for r in rows) / len(rows), 4)
        passed = bool(must >= 0.80); all_pass = all_pass and passed
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss_mean": round(sum(losses) / len(losses), 4),
                            "holdout_v2_must": must, "holdout_v2_exact": ex, "passed_seed": passed, "holdout_details": rows})
        print("SEED_DONE", seed, {"loss": round(sum(losses) / len(losses), 4), "holdout_v2_must": must, "holdout_v2_exact": ex,
              "passed_seed": passed, "elapsed_s": round(time.time() - t0, 1)}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_holdout_v2_must"] = round(sum(r["holdout_v2_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_v2_exact"] = round(sum(r["holdout_v2_exact"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "KB_n", "top5_retrieval_baseline", "mean_holdout_v2_must", "mean_holdout_v2_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
