# -*- coding: utf-8 -*-
"""E5a / L1：公版书字符级语言模型（DirectML；无 memory token；不是大模型成果）。"""
import json, os, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "l1_char_lm_results.json")
V = 256; D = 256; LAYERS = 6; HEADS = 4; FF = 1024; MAXLEN = 128; SEQ = 128


class L1CharGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=HEADS, dim_feedforward=FF,
                                                               dropout=0.0, batch_first=True, activation="gelu")
                                     for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
    def forward(self, ids):
        dev = ids.device; B, L = ids.shape
        h = self.tok(ids) + self.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


def main():
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))].replace("\r\n", "\n")
    chars = sorted(set(body)); stoi = {c: i for i, c in enumerate(chars)}
    arr = [stoi.get(c, 0) for c in body]
    split = int(len(arr) * 0.8)
    tr_arr, va_arr = arr[:split], arr[split:]
    def make_data(arr):
        xs, ys = [], []
        for i in range(0, len(arr) - SEQ - 1, SEQ // 2):
            xs.append(arr[i:i + SEQ]); ys.append(arr[i + 1:i + SEQ + 1])
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)
    Xtr, Ytr = make_data(tr_arr); Xva, Yva = make_data(va_arr)
    # unigram baseline
    counts = torch.bincount(torch.tensor(tr_arr), minlength=len(chars)).float()
    prob = counts / counts.sum(); unigram_ce = float(-(prob[prob > 0] * prob[prob > 0].log()).sum())
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception:
        device = torch.device("cpu")
    torch.manual_seed(0)
    m = L1CharGPT().to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    res = {"note": "E5a L1 character LM on book_analects; no memory tokens; not large-model claim",
           "device": str(device), "vocab": len(chars), "params": sum(p.numel() for p in m.parameters()),
           "train_seq": len(Xtr), "val_seq": len(Xva), "unigram_val_ce": round(unigram_ce, 3), "steps": 300}
    t0 = time.perf_counter(); losses = []
    for step in range(300):
        idx = torch.randint(0, len(Xtr), (16,))
        x = Xtr[idx].to(device); y = Ytr[idx].to(device)
        loss = F.cross_entropy(m(x)[:, :-1, :].reshape(-1, V), y[:, :-1].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == 299: losses.append(round(float(loss), 3))
    m.eval(); val_losses = []
    with torch.no_grad():
        for i in range(0, min(len(Xva), 32 * 16), 32):
            x = Xva[i:i + 32].to(device); y = Yva[i:i + 32].to(device)
            val_losses.append(float(F.cross_entropy(m(x)[:, :-1, :].reshape(-1, V), y[:, :-1].reshape(-1))))
    val_ce = sum(val_losses) / max(1, len(val_losses))
    res.update({"elapsed_s": round(time.perf_counter() - t0, 1), "train_loss_progress": losses,
                "val_ce": round(val_ce, 3), "val_ppl": round(math.exp(min(20.0, val_ce)), 2),
                "passed_baseline": bool(val_ce < unigram_ce), "passed_strict_3": bool(val_ce < 3.0)})
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
