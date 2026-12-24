# -*- coding: utf-8 -*-
"""asst_sentence_probe.py — 造句/续写探针（“他学过论语，我们不考他论语，考他造句”）
A) L0_all 学校模型（129,734 参数，中文 326 字）：给一个词，贪心生成 40 字。
B) 论语字符 LM（E5a，l1_char_lm.py 同配方：4.9M 参数，英译论语 75 字符，300 步）：
   重训、保存权重，再给开头让它续写 80 字符（这就是它“造句”的底子）。
输出：asst_sentence_probe_results.json
"""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L0_all import SchoolGPT, greedy
from l1_char_lm import L1CharGPT, SEQ

OUT = os.path.join(HERE, "asst_sentence_probe_results.json")
W_LM = os.path.join(HERE, "e5a_l1_char_lm_weights.pt")

def part_a():
    ck = torch.load(os.path.join(HERE, "asst_school_L0_all_weights.pt"), map_location="cpu")
    vocab = ck["vocab"]; inv = {v: k for k, v in vocab.items()}
    m = SchoolGPT(ck["V"]); m.load_state_dict(ck["state_dict"]); m.eval()
    rows = []
    for p in ["家", "鱼", "灯", "树", "船", "太阳", "我们", "世界", "家 人", "我"]:
        g = greedy(m, vocab, inv, p, max_new=40)
        rows.append({"prompt": p, "gen": g})
        print("L0", p, "=>", g, flush=True)
    return rows

def part_b():
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))].replace("\r\n", "\n")
    chars = sorted(set(body)); stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for i, c in enumerate(chars)}
    nv = len(chars); print("analects chars", nv, flush=True)
    arr = [stoi.get(c, 0) for c in body]
    split = int(len(arr) * 0.8); tr_arr = arr[:split]
    xs, ys = [], []
    for i in range(0, len(tr_arr) - SEQ - 1, SEQ // 2):
        xs.append(tr_arr[i:i + SEQ]); ys.append(tr_arr[i + 1:i + SEQ + 1])
    Xtr = torch.tensor(xs); Ytr = torch.tensor(ys)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception:
        device = torch.device("cpu")
    print("device", device, flush=True)
    torch.manual_seed(0)
    m = L1CharGPT().to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    t0 = time.perf_counter(); losses = []
    for step in range(300):
        idx = torch.randint(0, len(Xtr), (16,))
        x = Xtr[idx].to(device); y = Ytr[idx].to(device)
        loss = F.cross_entropy(m(x)[:, :-1, :].reshape(-1, 256), y[:, :-1].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == 299:
            losses.append(round(float(loss), 3))
    m.eval(); elapsed = round(time.perf_counter() - t0, 1)
    torch.save({"state_dict": m.state_dict(), "chars": chars, "params": sum(p.numel() for p in m.parameters())}, W_LM)

    def gen(prompt, n=80):
        ids = [stoi[c] for c in prompt if c in stoi]
        out = "".join(itos[i] for i in ids)
        with torch.no_grad():
            for _ in range(n):
                x = torch.tensor([ids], device=device)
                logits = m(x)[0, -1, :nv]
                nxt = int(logits.argmax())
                ids.append(nxt); out += itos[nxt]
        return out

    rows = []
    for p in ["The master said, ", "A man who ", "What is ", "The superior man ", "Learn ", "It is "]:
        g = gen(p, 80)
        rows.append({"prompt": p, "gen": g})
        print("LM", repr(p), "=>", repr(g), flush=True)
    return {"device": str(device), "elapsed_s": elapsed, "params": sum(p.numel() for p in m.parameters()),
            "train_loss_progress": losses, "rows": rows, "weights": W_LM}

def main():
    res = {"note": "sentence probe: L0_all Chinese (prompt=word -> greedy 40 chars); Analects L1 char LM (E5a recipe retrained, continuation 80 chars)",
           "part_a_L0_chinese": part_a(), "part_b_analects_lm": part_b()}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved", OUT, flush=True)

if __name__ == "__main__":
    main()
