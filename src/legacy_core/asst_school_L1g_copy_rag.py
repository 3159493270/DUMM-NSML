# -*- coding: utf-8 -*-
"""L1g：拷贝增强 RAG（拷贝样本 + 问答-资料样本）；toy，非 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import asst_school_L1f_rag as F1
from asst_school_L1 import make_seq

OUT_R = os.path.join(HERE, "asst_school_L1g_results.json")
OUT_H = os.path.join(HERE, "asst_school_L1g_holdout_results.json")
STEPS = 350; BATCH = 8; LR = 5e-4
SEEDS = [20261221, 20261222, 20261223]


def main():
    para = F1.load_para(); holdout = F1.load_holdout(); kb = para
    # 使用 L1f 的扩展词表构造（加入 RAG 格式与答案字符）
    vocab, extras = F1.build_vocab(para, holdout)
    F1.vocab = vocab; F1.inv = {int(v): k for k, v in vocab.items()}; F1.V = len(vocab); F1.kb = kb
    inv = F1.inv; V = F1.V
    base_must = round(sum(all(c in F1.retrieve(h["prompt"], kb)[0]["answer"] for c in h["must_contain"]) for h in holdout) / len(holdout), 4)
    print("V", V, "extras", len(extras), "train", len(para), "holdout", len(holdout), "retrieval_baseline", base_must, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = F1.SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1g copy-augmented retrieval RAG; 94 KB (no frozen holdout); frozen holdout 18; retrieval baseline; toy; NOT pure parametric/AGI",
           "pre_registration": "L1g-检索拷贝RAG-pre-registration-20261221.md", "device": str(device), "params": params,
           "vocab": V, "retrieval_baseline_must": base_must, "steps": STEPS, "seeds": SEEDS, "runs": []}
    all_pass = True
    answers = list({x["answer"] for x in kb})
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = F1.SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time()
        losses = []
        for step in range(STEPS):
            items = []
            # 4 条拷贝样本（随机 KB 答案）
            for _ in range(4):
                ans = rng.choice(answers)
                items.append({"prompt": "资料：" + ans + " 答：", "answer": ans})
            # 4 条问答-资料样本
            for _ in range(4):
                it = rng.choice(para); best, _ = F1.retrieve(it["prompt"], kb)
                items.append({"prompt": F1.rag_prompt(it["prompt"], best["answer"]), "answer": it["answer"]})
            xs, ys, ms = [], [], []
            for it in items:
                seq, plen = make_seq(vocab, it["prompt"], it["answer"])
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
        rows = F1.eval_items(m, holdout, kb, device)
        must = round(sum(r.get("must_ok", False) for r in rows) / len(rows), 4)
        ex = round(sum(r["exact"] for r in rows) / len(rows), 4)
        passed = bool(must >= 0.70); all_pass = all_pass and passed
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss": round(sum(losses) / len(losses), 4),
                            "holdout_must": must, "holdout_exact": ex, "passed_seed": passed, "holdout_details": rows})
        print("SEED_DONE", seed, {"loss": round(sum(losses) / len(losses), 4), "holdout_must": must, "holdout_exact": ex, "passed_seed": passed, "elapsed_s": round(time.time() - t0, 1)}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump({"note": "L1g holdout details", "runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "details": r["holdout_details"]} for r in res["runs"]]},
              open(OUT_H, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("params", "retrieval_baseline_must", "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
