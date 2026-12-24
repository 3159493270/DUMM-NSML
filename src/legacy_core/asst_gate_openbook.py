# -*- coding: utf-8 -*-
"""刀三：开卷教材 —— 把教材“放在记忆里、模型只看不背”（L0 SchoolGPT 129,734，V=326 chars）
格式：[BOS] + 3 条教材(Q：A。) + [SEP] + 问题 + [SEP] + 答案 + [EOS]
训练：70% 问题在记忆里 → 答原答案；30% 问题不在记忆里 → 答“查不到”
判据：in-memory ≥0.80 且 not-in-memory(查不到) ≥0.80；无记忆对照 <0.20。
输出：asst_gate_openbook_results.json
"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L0_all import SchoolGPT

OUT = os.path.join(HERE, "asst_gate_openbook_results.json")
PAD, BOS, EOS, SEP = 0, 1, 2, 3
STEPS = 3000; BATCH = 32; LR = 1e-3; SEED = 20261221; K = 3

def norm(s): return str(s).replace("\n", "").replace("\r", "").strip()

def load_entries():
    qa = json.load(open(os.path.join(ROOT, "教材", "qa_家谱与来历.json"), encoding="utf-8"))
    dl = json.load(open(os.path.join(ROOT, "教材", "dialogue.json"), encoding="utf-8"))
    E = []
    for q in qa["questions"]: E.append((norm(q["q"]), norm(q["a"])))
    for p in dl["pairs"]: E.append((norm(p["q"]), norm(p["a"])))
    return E

def enc(vocab, s): return [vocab[c] for c in s if c in vocab]

def build(vocab, mem_idx, entries, q_idx, ans):
    mem = "".join(f"{entries[i][0]}：{entries[i][1]}。" for i in mem_idx)
    ids = [BOS] + enc(vocab, mem) + [SEP] + enc(vocab, entries[q_idx][0]) + [SEP] + enc(vocab, ans) + [EOS]
    # answer start = position after second SEP
    sep_pos = [i for i, t in enumerate(ids) if t == SEP]
    return ids, sep_pos[1] + 1

def make_episode(vocab, entries, gen):
    k_idx = random.sample(range(len(entries)), K)
    if random.random() < 0.7:
        q = random.choice(k_idx); ans = entries[q][1]
    else:
        q = random.choice([i for i in range(len(entries)) if i not in k_idx]); ans = "查不到"
    ids, astart = build(vocab, k_idx, entries, q, ans)
    return ids, astart

def collate(vocab, entries, gen, n=32):
    xs, ys, ms = [], [], []
    for _ in range(n):
        ids, astart = make_episode(vocab, entries, gen)
        x = ids[:-1]; y = ids[1:]; m = [0]*len(x)
        for i in range(astart-1, len(x)): m[i] = 1
        xs.append(x); ys.append(y); ms.append(m)
    L = max(len(x) for x in xs)
    X = torch.zeros((n, L), dtype=torch.long); Y = torch.zeros((n, L), dtype=torch.long); M = torch.zeros((n, L))
    for i, (x, y, m) in enumerate(zip(xs, ys, ms)):
        X[i,:len(x)] = torch.tensor(x); Y[i,:len(y)] = torch.tensor(y); M[i,:len(m)] = torch.tensor(m)
    return X, Y, M

def greedy(m, vocab, inv, prefix, max_new=40):
    ids = list(prefix); out = []
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([ids]); nxt = int(m(x)[0, -1].argmax())
            if nxt == EOS: break
            ids.append(nxt); out.append(nxt)
    return "".join(inv.get(i, "?") for i in out)

def main():
    vocab = json.load(open(os.path.join(HERE, "asst_school_L0_all_vocab.json"), encoding="utf-8"))["vocab"]
    inv = {v: k for k, v in vocab.items()}; V = len(vocab)
    entries = load_entries()
    print("entries", len(entries), "V", V, flush=True)
    random.seed(SEED); torch.manual_seed(SEED)
    m = SchoolGPT(V); opt = torch.optim.Adam(m.parameters(), lr=LR)
    t0 = time.time()
    for step in range(STEPS):
        X, Y, M = collate(vocab, entries, None, BATCH)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0: print("step", step, "loss", round(float(loss), 4), round(time.time()-t0, 1), flush=True)
    m.eval()
    # eval
    g = random.Random(999)
    def eval_episodes(n, mode):
        ok = 0
        for _ in range(n):
            k_idx = g.sample(range(len(entries)), K)
            if mode == "in":
                q = g.choice(k_idx); ans = entries[q][1]
            else:
                q = g.choice([i for i in range(len(entries)) if i not in k_idx]); ans = "查不到"
            ids, _ = build(vocab, k_idx, entries, q, ans)
            got = greedy(m, vocab, inv, ids[:ids.index(SEP, ids.index(SEP)+1)+1])
            ok += int(got.strip() == ans.strip())
        return round(ok/n, 3)
    res = {"note": "gate cut 3: open-book L0 curriculum — memory in sequence, model reads not memorizes; toy; NOT AGI/LLM",
           "seed": SEED, "K": K, "steps": STEPS, "elapsed_s": round(time.time()-t0, 1)}
    res["in_memory"] = eval_episodes(128, "in")
    res["not_in_memory_say_dont_know"] = eval_episodes(64, "out")
    # no-memory control: 同样问题、不给记忆
    ok = 0; g2 = random.Random(998)
    for _ in range(64):
        q = g2.randrange(len(entries)); ans = entries[q][1]
        ids = [BOS] + [SEP] + enc(vocab, entries[q][0]) + [SEP]
        got = greedy(m, vocab, inv, ids); ok += int(got.strip() == ans.strip())
    res["no_memory_control"] = round(ok/64, 3)
    res["passed_prereg"] = bool(res["in_memory"] >= 0.80 and res["not_in_memory_say_dont_know"] >= 0.80 and res["no_memory_control"] < 0.20)
    res["params"] = sum(p.numel() for p in m.parameters())
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
