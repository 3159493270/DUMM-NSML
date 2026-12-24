# -*- coding: utf-8 -*-
"""L1m：KB v2（冻结55+增强94）+ 纯拷贝 RAG 1500 步，新留出 v2（16题）；toy，检索+拷贝线。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); TEACH = os.path.join(ROOT, "教材")
sys.path.insert(0, HERE)
import asst_school_L1f_rag as F1
from asst_school_L1 import make_seq

OUT_R = os.path.join(HERE, "asst_school_L1m_results.json")
STEPS = 1500; BATCH = 8; LR = 5e-4
SEEDS = [20261221, 20261222, 20261223]


def load_kb2():
    kb = F1.load_para()  # 94 enhanced
    qa = json.load(open(os.path.join(TEACH, "qa_家谱与来历.json"), encoding="utf-8"))
    dl = json.load(open(os.path.join(TEACH, "dialogue.json"), encoding="utf-8"))
    si = open(os.path.join(TEACH, "self_intro.txt"), encoding="utf-8").read().strip()
    seen = {x["prompt"] for x in kb}
    for q in qa["questions"]:
        if q["q"] not in seen:
            kb.append({"id": q["id"], "prompt": q["q"], "answer": q["a"]}); seen.add(q["q"])
    for p in dl["pairs"]:
        if p["q"] not in seen:
            kb.append({"id": p["id"], "prompt": p["q"], "answer": p["a"]}); seen.add(p["q"])
    if "介绍一下你自己" not in seen:
        kb.append({"id": "self-01", "prompt": "介绍一下你自己", "answer": si})
    return kb


def load_holdout2():
    d = json.load(open(os.path.join(TEACH, "qa_留出_v2.json"), encoding="utf-8"))
    return [{"id": x["id"], "prompt": x["q"], "answer": x["a"], "must_contain": x.get("must_contain", [])} for x in d["questions"]]


def main():
    kb = load_kb2(); hold = load_holdout2()
    vocab, extras = F1.build_vocab(kb, hold)
    F1.vocab = vocab; F1.inv = {int(v): k for k, v in vocab.items()}; F1.V = len(vocab); F1.kb = kb
    inv = F1.inv; V = F1.V
    base_must = round(sum(all(c in F1.retrieve(h["prompt"], kb)[0]["answer"] for c in h["must_contain"]) for h in hold) / len(hold), 4)
    answers = list({x["answer"] for x in kb})
    print("KB", len(kb), "V", V, "extras", len(extras), "holdout_v2", len(hold), "retrieval_baseline", base_must, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = F1.SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1m KB v2 (94 enhanced + 55 frozen) pure-copy RAG 1500 steps; new holdout v2 16; ceiling=retrieval baseline; toy; NOT parametric memory/AGI",
           "pre_registration": "L1m-KBv2拷贝RAG-pre-registration-20261221.md", "device": str(device), "params": params,
           "KB_n": len(kb), "vocab": V, "extras": len(extras), "holdout_n": len(hold), "retrieval_baseline_must": base_must,
           "seeds": SEEDS, "runs": [], "old_holdout_note": "旧 qa_留出.json 18 题保持冻结，本轮不用它选参"}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = F1.SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time(); losses = []
        for step in range(STEPS):
            xs, ys, ms = [], [], []
            for _ in range(BATCH):
                it = rng.choice(kb); ctx = rng.choice(answers)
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
        rows = F1.eval_items(m, hold, kb, device)
        must = round(sum(r.get("must_ok", False) for r in rows) / len(rows), 4)
        ex = round(sum(r["exact"] for r in rows) / len(rows), 4)
        passed = bool(must >= 0.80); all_pass = all_pass and passed
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss_mean": round(sum(losses) / len(losses), 4),
                            "holdout_v2_must": must, "holdout_v2_exact": ex, "passed_seed": passed, "holdout_v2_details": rows})
        print("SEED_DONE", seed, {"loss": round(sum(losses) / len(losses), 4), "holdout_v2_must": must, "holdout_v2_exact": ex,
              "passed_seed": passed, "elapsed_s": round(time.time() - t0, 1)}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_holdout_v2_must"] = round(sum(r["holdout_v2_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_v2_exact"] = round(sum(r["holdout_v2_exact"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "KB_n", "retrieval_baseline_must", "mean_holdout_v2_must", "mean_holdout_v2_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
