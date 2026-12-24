# -*- coding: utf-8 -*-
"""l1_dict_prose_diag.py: 6.8M L1 SchoolL1GPT curriculum diagnostic.
Step 1: next-char LM on dictionary + prose (new curriculum).
Step 2: short-answer fine-tune on 94 QA pairs.
Step 3: diagnostic test on DeepSeek v4 de-literal (spent; NOT formal).
1 seed; CPU; no T2/T3.
"""
import json, os, random, time, torch
import torch.nn.functional as F
import sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, greedy, norm, make_seq, collate, PAD, BOS, EOS, SEP, D, LAYERS, HEADS, FF, MAXLEN

OUT = os.path.join(HERE, "l1_dict_prose_v2_diag_results.json")


def main():
    torch.manual_seed(20261291); rng = random.Random(20261291)
    cur = json.load(open(os.path.join(ROOT, "教材", "curriculum_dict_prose_v2.json"), encoding="utf-8"))
    # curriculum text: dictionary as definition/synonym/example lines + prose
    dlines = []
    for d in cur["dictionary"]:
        dlines.append(f"{d['word']}：{d['meaning']} 近义：{'、'.join(d['synonyms'])}。例句：{d['example']}")
    prose = cur["prose"]
    text = "\n".join(dlines + prose)
    qa1 = json.load(open(os.path.join(ROOT, "教材", "qa_短答训练.json"), encoding="utf-8"))["items"]
    qa2 = json.load(open(os.path.join(ROOT, "教材", "qa_paraphrase_train.json"), encoding="utf-8"))["items"]
    train = [{"prompt": norm(x["q"]), "answer": norm(x["a"])} for x in qa1] + [{"prompt": norm(x["prompt"]), "answer": norm(x["answer"])} for x in qa2]
    v4 = json.load(open(os.path.join(HERE, "new_holdout_v4_deepseek_frozen.json"), encoding="utf-8"))["items"]
    # vocab from curriculum + train + test (vocab only, no test labels in training)
    chars = set(text)
    for x in train: chars |= set(x["prompt"] + x["answer"])
    for it in v4: chars |= set(it["q"] + it["a"])
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<sep>": 3}
    for ch in sorted(chars):
        if ch not in vocab: vocab[ch] = len(vocab)
    inv = {v: k for k, v in vocab.items()}; V = len(vocab)
    print("V", V, "train", len(train), "text_chars", len(text), flush=True)
    # pretrain LM windows
    ids = [vocab[c] for c in text if c in vocab]
    W = 128
    windows = [ids[i:i+W+1] for i in range(0, len(ids)-W, W//2)]
    T = torch.tensor(windows, dtype=torch.long)
    m = SchoolL1GPT(V); params = sum(p.numel() for p in m.parameters()); print("params", params, flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    t0 = time.time(); pre = 600
    for step in range(pre):
        idx = torch.randint(0, len(T), (8,))
        x = T[idx, :-1]; y = T[idx, 1:]
        loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0 or step == pre-1:
            print("LM", step, round(float(loss.detach()), 4), flush=True)
    # QA fine-tune
    qa_steps = 1200
    for step in range(qa_steps):
        batch = [rng.choice(train) for _ in range(8)]
        X, Y, M = collate(vocab, batch)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 400 == 0 or step == qa_steps-1:
            print("QA", step, round(float(loss.detach()), 4), flush=True)
    # eval v4 (spent; diagnostic only)
    m.eval(); rows = []
    with torch.no_grad():
        for it in v4:
            pred = greedy(m, vocab, inv, it["q"], torch.device("cpu"), max_new=80)
            must = all(s in pred for s in it["must_contain"])
            rows.append({"id": it["id"], "q": it["q"], "want": it["a"], "got": pred,
                         "must": bool(must), "exact": pred.strip() == it["a"].strip(),
                         "source_kb_id": it["source_kb_id"]})
    n = len(rows); must = round(sum(r["must"] for r in rows)/n, 4); exact = round(sum(r["exact"] for r in rows)/n, 4)
    out = {"note": "Diagnostic: SchoolL1GPT 6.8M after dictionary+prose LM pretrain and 94 QA fine-tune; test on spent DeepSeek v4; NOT Gate2c/T2/T3",
           "params": params, "vocab": V, "curriculum_chars": len(text), "lm_steps": pre, "qa_steps": qa_steps,
           "elapsed_s": round(time.time()-t0, 1), "n": n, "must": must, "exact": exact,
           "B_must": 0.1000, "rows": rows}
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: out[k] for k in ("params", "vocab", "elapsed_s", "must", "exact", "B_must")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

