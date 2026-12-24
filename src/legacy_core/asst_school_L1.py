# -*- coding: utf-8 -*-
"""asst_school_L1.py — L1 上学（char-level ~6.8M，DirectML；3 seeds；预注册见 _coop/L1-上学-pre-registration-20261221.md）。
训练：冻结 55 条文本教材（26 QA + 28 对话 + 1 自介）；留出：教材/qa_留出.json（18 题，不参与训练）。
不是 AGI/大模型；toy 行为线 L1。"""
import difflib, json, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
TEACH = os.path.join(ROOT, "教材")
OUT_W = os.path.join(HERE, "asst_school_L1_weights.pt")
OUT_V = os.path.join(HERE, "asst_school_L1_vocab.json")
OUT_R = os.path.join(HERE, "asst_school_L1_results.json")
OUT_H = os.path.join(HERE, "asst_school_L1_holdout_results.json")
PAD, BOS, EOS, SEP = 0, 1, 2, 3
MAXLEN = 512; D, LAYERS, HEADS, FF = 300, 6, 4, 1200
STEPS = 1200; BATCH = 8; LR = 5e-4
SEEDS = [20261221, 20261222, 20261223]


def norm(s): return s.replace("\n", "").replace("\r", "").strip()


def load_train():
    qa = json.load(open(os.path.join(TEACH, "qa_家谱与来历.json"), encoding="utf-8"))
    dl = json.load(open(os.path.join(TEACH, "dialogue.json"), encoding="utf-8"))
    si = open(os.path.join(TEACH, "self_intro.txt"), encoding="utf-8").read().strip()
    entries = []
    for q in qa["questions"]:
        entries.append({"kind": "qa", "id": q["id"], "prompt": norm(q["q"]), "answer": norm(q["a"])})
    for p in dl["pairs"]:
        entries.append({"kind": "dlg", "id": p["id"], "prompt": norm(p["q"]), "answer": norm(p["a"])})
    entries.append({"kind": "self", "id": "self-01", "prompt": "介绍一下你自己", "answer": norm(si)})
    return entries


def load_holdout():
    qa = json.load(open(os.path.join(TEACH, "qa_留出.json"), encoding="utf-8"))
    return [{"kind": "holdout", "id": q["id"], "category": q.get("category", ""),
             "prompt": norm(q["q"]), "answer": norm(q["a"]), "must_contain": q.get("must_contain", [])}
            for q in qa["questions"]]


class SchoolL1GPT(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=HEADS, dim_feedforward=FF,
                                                               dropout=0.0, batch_first=True, activation="gelu")
                                     for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
    def forward(self, ids):
        B, L = ids.shape; dev = ids.device
        h = self.tok(ids) + self.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


def enc(vocab, s): return [vocab[c] for c in norm(s) if c in vocab]
def make_seq(vocab, prompt, answer):
    p = enc(vocab, prompt); a = enc(vocab, answer); return [BOS] + p + [SEP] + a + [EOS], 1 + len(p) + 1


def collate(vocab, batch):
    xs, ys, ms = [], [], []
    for e in batch:
        seq, plen = make_seq(vocab, e["prompt"], e["answer"])
        x = seq[:-1]; y = seq[1:]; m = [0] * len(x)
        for i in range(plen - 1, len(x)): m[i] = 1
        xs.append(x); ys.append(y); ms.append(m)
    L = max(len(x) for x in xs)
    X = torch.full((len(xs), L), PAD, dtype=torch.long); Y = torch.full((len(xs), L), PAD, dtype=torch.long)
    M = torch.zeros((len(xs), L), dtype=torch.float32)
    for i, (x, y, m) in enumerate(zip(xs, ys, ms)):
        X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(m)] = torch.tensor(m)
    return X, Y, M


def greedy(m, vocab, inv, prompt, device, max_new=300):
    m.eval(); pids = enc(vocab, prompt); ids = [BOS] + pids + [SEP]; pref = len(ids)
    with torch.no_grad():
        for _ in range(max_new):
            if len(ids) >= MAXLEN: break
            x = torch.tensor([ids], dtype=torch.long, device=device)
            nxt = int(m(x)[0, -1].argmax().item())
            if nxt == EOS: break
            ids.append(nxt)
    return "".join(inv[i] for i in ids[pref:])


def evaluate(m, vocab, inv, entries, device):
    rows = []
    for e in entries:
        pred = greedy(m, vocab, inv, e["prompt"], device)
        r = {"id": e["id"], "kind": e["kind"], "prompt": e["prompt"], "want": e["answer"], "got": pred,
             "exact": pred.strip() == e["answer"].strip()}
        if e.get("must_contain"):
            r["must_contain"] = e["must_contain"]
            r["must_ok"] = all(c in pred for c in e["must_contain"])
        rows.append(r)
    return rows


def main():
    entries = load_train(); holdout = load_holdout()
    # 词表：优先冻结教材的 L0 vocab（含全部教材字符）；否则从训练 55 条+冻结教材构建
    if os.path.exists(OUT_V):
        vocab = json.load(open(OUT_V, encoding="utf-8"))["vocab"]
    else:
        from asst_school_L0_all import load_entries, build_vocab
        vocab = build_vocab(load_entries())
        json.dump({"vocab": vocab}, open(OUT_V, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    inv = {int(v): k for k, v in vocab.items()}; V = len(vocab)
    # OOV 检查
    oov_train = sorted({c for e in entries for c in e["prompt"] + e["answer"] if c not in vocab})
    oov_hold = sorted({c for e in holdout for c in e["prompt"] + e["answer"] if c not in vocab})
    maxlen = max(len(make_seq(vocab, e["prompt"], e["answer"])[0]) for e in entries + holdout)
    duplicates = sorted({e["prompt"] for e in entries} & {e["prompt"] for e in holdout})
    print("V", V, "train", len(entries), "holdout", len(holdout), "maxlen", maxlen,
          "oov_train", oov_train, "oov_hold", oov_hold, "dup_prompts", duplicates, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("DirectML unavailable, CPU fallback:", ex, flush=True)
    torch.manual_seed(0)
    m0 = SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); print("params", params, "device", device, flush=True)
    del m0
    res = {"note": "L1 school (char-level ~6.8M; 55 frozen text entries; holdout 18; toy; NOT AGI/LLM)",
           "device": str(device), "params": params, "vocab": V, "train_entries": len(entries), "holdout_entries": len(holdout),
           "max_seq_len": maxlen, "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "oov_train": oov_train, "oov_holdout": oov_hold, "duplicate_prompts": duplicates,
           "pre_registration": "L1-上学-pre-registration-20261221.md", "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); rng = random.Random(seed)
        t0 = time.time(); hist = []
        for step in range(1, STEPS + 1):
            batch = [rng.choice(entries) for _ in range(BATCH)]
            X, Y, M = collate(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
            logits = m(X)
            # 注意：DirectML 上 (loss * M.reshape(-1)).sum()/M.sum() 会得到 0 梯度；
            # 改为选中 answer 位置的交叉熵（数学上同一 loss，CPU/DML 均正常）。
            sel = M.reshape(-1) > 0
            loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 200 == 0 or step == STEPS:
                hist.append({"step": step, "loss": round(float(loss.detach().cpu()), 4)})
                print("seed", seed, "step", step, "loss", hist[-1]["loss"], "sec", round(time.time() - t0, 1), flush=True)
        train_rows = evaluate(m, vocab, inv, entries, device)
        hold_rows = evaluate(m, vocab, inv, holdout, device)
        train_exact = round(sum(r["exact"] for r in train_rows) / len(train_rows), 4)
        hold_must = round(sum(r.get("must_ok", False) for r in hold_rows) / len(hold_rows), 4)
        hold_exact = round(sum(r["exact"] for r in hold_rows) / len(hold_rows), 4)
        qa_exact = round(sum(r["exact"] for r in train_rows if r["kind"] == "qa") / 26, 4)
        dlg_exact = round(sum(r["exact"] for r in train_rows if r["kind"] == "dlg") / 28, 4)
        self_exact = [r["exact"] for r in train_rows if r["kind"] == "self"][0]
        passed = bool(train_exact >= 0.90 and hold_must >= 0.70)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "loss_trace": hist,
               "train_exact": train_exact, "qa_exact": qa_exact, "dlg_exact": dlg_exact, "self_exact": self_exact,
               "holdout_must": hold_must, "holdout_exact": hold_exact, "passed_seed": passed,
               "train_wrong": [r for r in train_rows if not r["exact"]],
               "holdout_details": hold_rows}
        res["runs"].append(run)
        print("SEED_DONE", seed, {k: run[k] for k in ("train_exact", "qa_exact", "dlg_exact", "self_exact", "holdout_must", "holdout_exact", "passed_seed", "elapsed_s")}, flush=True)
        if seed == SEEDS[-1]:
            torch.save({"state_dict": m.state_dict(), "V": V, "D": D, "LAYERS": LAYERS, "HEADS": HEADS,
                        "FF": FF, "MAXLEN": MAXLEN, "vocab": vocab, "seed": seed}, OUT_W)
    res["all_seeds_passed"] = bool(all_pass)
    res["passed_prereg"] = bool(all_pass)
    res["mean_train_exact"] = round(sum(r["train_exact"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_must"] = round(sum(r["holdout_must"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_holdout_exact"] = round(sum(r["holdout_exact"] for r in res["runs"]) / len(SEEDS), 4)
    # 单独保存 holdout 明细，便于核对
    json.dump({"note": "L1 holdout details per seed", "runs": [{"seed": r["seed"], "holdout_must": r["holdout_must"], "details": r["holdout_details"]} for r in res["runs"]]},
              open(OUT_H, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_train_exact", "mean_holdout_must", "mean_holdout_exact", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
