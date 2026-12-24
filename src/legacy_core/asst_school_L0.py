# -*- coding: utf-8 -*-
"""asst_school_L0.py — 小家伙上学 day1（L0 行为线）：
教材 = 教材/qa_家谱与来历.json（26 题）+ dialogue.json（28 对）+ self_intro.txt。
char-level 小 Transformer（同 v34 骨架，词表按教材字符建），下一 token 预测，
只对“答”部分算损失；训完贪心解码，看它认不认得人、说不说得出话来。
输出：asst_school_L0_weights.pt / asst_school_vocab.json / asst_school_L0_results.json
note：L0 行为线（同一套教材考同一套题，非泛化测试；不是 AGI）。
"""
import json, os, sys, time, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEACH = os.path.join(ROOT, "教材")
OUT_W = os.path.join(HERE, "asst_school_L0_weights.pt")
OUT_V = os.path.join(HERE, "asst_school_vocab.json")
OUT_R = os.path.join(HERE, "asst_school_L0_results.json")

PAD, BOS, EOS, SEP = 0, 1, 2, 3
MAXLEN = 320
D, LAYERS, HEADS, FF = 64, 2, 4, 128
STEPS = 3000
BATCH = 32
LR = 1e-3
SEED = 20261221

def norm(s):
    return s.replace("\n", "").replace("\r", "")

def load_teaching():
    qa = json.load(open(os.path.join(TEACH, "qa_家谱与来历.json"), encoding="utf-8"))
    dl = json.load(open(os.path.join(TEACH, "dialogue.json"), encoding="utf-8"))
    si = open(os.path.join(TEACH, "self_intro.txt"), encoding="utf-8").read().strip()
    return qa, dl, si

def build_entries(qa, dl, si):
    entries = []
    for q in qa["questions"]:
        entries.append({"kind": "qa", "prompt": norm(q["q"]), "answer": norm(q["a"]),
                        "must_contain": q.get("must_contain", [])})
    for p in dl["pairs"]:
        entries.append({"kind": "dlg", "prompt": norm(p["q"]), "answer": norm(p["a"]), "must_contain": []})
    entries.append({"kind": "self", "prompt": "介绍一下你自己", "answer": norm(si), "must_contain": []})
    return entries

def build_vocab(entries):
    chars = set()
    for e in entries:
        chars |= set(e["prompt"]) | set(e["answer"])
    chars = sorted(c for c in chars if c not in "\n\r\t")
    vocab = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<sep>": SEP}
    for i, c in enumerate(chars, start=4):
        vocab[c] = i
    return vocab

class SchoolGPT(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.tok = nn.Embedding(V, D)
        self.typ = nn.Embedding(4, D)
        self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=D, nhead=HEADS, dim_feedforward=FF,
                                       dropout=0.0, batch_first=True, activation="gelu")
            for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)

    def forward(self, ids):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(torch.ones_like(ids)) + self.pos(torch.arange(L, device=ids.device))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=ids.device), diagonal=1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h)

def enc(vocab, s):
    return [vocab[c] for c in norm(s) if c in vocab]

def make_seq(vocab, e):
    p = enc(vocab, e["prompt"]); a = enc(vocab, e["answer"])
    seq = [BOS] + p + [SEP] + a + [EOS]
    plen = 1 + len(p) + 1
    return seq, plen

def collate(vocab, entries, batch):
    xs, ys, ms = [], [], []
    for e in batch:
        seq, plen = make_seq(vocab, e)
        x = seq[:-1]; y = seq[1:]
        m = [0] * len(x)
        for i in range(plen - 1, len(x)):
            m[i] = 1
        xs.append(x); ys.append(y); ms.append(m)
    L = max(len(x) for x in xs)
    X = torch.full((len(xs), L), PAD, dtype=torch.long)
    Y = torch.full((len(xs), L), PAD, dtype=torch.long)
    M = torch.zeros((len(xs), L), dtype=torch.float32)
    for i, (x, y, m) in enumerate(zip(xs, ys, ms)):
        X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(m)] = torch.tensor(m)
    return X, Y, M

def greedy(m, vocab, inv, prompt, max_new=260):
    m.eval()
    ids = [BOS] + enc(vocab, prompt) + [SEP]
    with torch.no_grad():
        for _ in range(max_new):
            if len(ids) >= MAXLEN:
                break
            x = torch.tensor([ids], dtype=torch.long)
            nxt = int(m(x)[0, -1].argmax())
            if nxt == EOS:
                break
            ids.append(nxt)
    return "".join(inv[i] for i in ids[1 + len(enc(vocab, prompt)) + 1:])

def evaluate(m, vocab, inv, entries):
    m.eval()
    out = {"qa": {"n": 0, "exact": 0, "must": 0, "wrong": []},
           "dlg": {"n": 0, "exact": 0, "must": 0, "wrong": []},
           "self": {"ratio": 0.0, "gen": ""}}
    for e in entries:
        pred = greedy(m, vocab, inv, e["prompt"])
        if e["kind"] == "self":
            import difflib
            out["self"]["ratio"] = round(difflib.SequenceMatcher(None, pred, e["answer"]).ratio(), 4)
            out["self"]["gen"] = pred[:400]
            continue
        k = e["kind"]
        ex = pred.strip() == e["answer"].strip()
        out[k]["n"] += 1
        out[k]["exact"] += int(ex)
        if e.get("must_contain"):
            mc = all(c in pred for c in e["must_contain"])
            out[k]["must"] += int(mc)
        elif ex:
            out[k]["must"] += 1
        if not ex and len(out[k]["wrong"]) < 8:
            out[k]["wrong"].append({"q": e["prompt"], "want": e["answer"], "got": pred})
    return out

def main():
    torch.manual_seed(SEED); random.seed(SEED)
    qa, dl, si = load_teaching()
    entries = build_entries(qa, dl, si)
    vocab = build_vocab(entries)
    inv = {v: k for k, v in vocab.items()}
    V = len(vocab)
    print("entries", len(entries), "V", V, "max_seq", max(len(make_seq(vocab, e)[0]) for e in entries), flush=True)
    json.dump({"vocab": vocab, "special": {"pad": PAD, "bos": BOS, "eos": EOS, "sep": SEP}},
              open(OUT_V, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    m = SchoolGPT(V)
    print("params", sum(p.numel() for p in m.parameters()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    rng = random.Random(SEED)
    t0 = time.time()
    hist = []
    for step in range(1, STEPS + 1):
        batch = [rng.choice(entries) for _ in range(BATCH)]
        X, Y, M = collate(vocab, entries, batch)
        logits = m(X)
        loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none")
        loss = (loss * M.reshape(-1)).sum() / M.sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            print("step", step, "loss", round(float(loss), 4), "sec", round(time.time() - t0, 1), flush=True)
            hist.append({"step": step, "loss": round(float(loss), 4)})
    res = {"note": "L0 school (behavior line) — same teaching set memorized; NOT generalization/AGI",
           "entries": len(entries), "vocab_size": V, "params": sum(p.numel() for p in m.parameters()),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seed": SEED,
           "elapsed_s": round(time.time() - t0, 1), "loss_trace": hist,
           "eval": evaluate(m, vocab, inv, entries)}
    torch.save({"state_dict": m.state_dict(), "V": V, "D": D, "LAYERS": LAYERS, "HEADS": HEADS,
                "MAXLEN": MAXLEN, "vocab": vocab}, OUT_W)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: (v if k != "eval" else {"qa_exact": v["qa"]["exact"], "qa_n": v["qa"]["n"],
         "qa_must": v["qa"]["must"], "dlg_exact": v["dlg"]["exact"], "dlg_n": v["dlg"]["n"],
         "self_ratio": v["self"]["ratio"]}) for k, v in res.items() if k != "loss_trace"},
         ensure_ascii=False), flush=True)
    print("saved", OUT_W, flush=True)

if __name__ == "__main__":
    main()
