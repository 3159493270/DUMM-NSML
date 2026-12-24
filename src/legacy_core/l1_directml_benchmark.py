# -*- coding: utf-8 -*-
"""L1 DirectML 可行性基准：d256/6层/4头/FF1024/vocab4096/seq256/bs16。
只测参数/步速/形状；不训练、不宣称学会任何任务；不是大模型训练。"""
import json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "l1_directml_benchmark.json")


class L1GPT(nn.Module):
    def __init__(self, vocab=4096, d=256, layers=6, heads=4, ff=1024, maxlen=256):
        super().__init__()
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(maxlen, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ff,
                                                               dropout=0.0, batch_first=True, activation="gelu")
                                     for _ in range(layers)])
        self.head = nn.Linear(d, vocab)
    def forward(self, ids):
        B, L = ids.shape
        dev = ids.device
        h = self.tok(ids) + self.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


def main():
    res = {"note": "L1 DirectML benchmark only; no training claim; not AGI"}
    try:
        import torch_directml
        device = torch_directml.device(); res["device"] = str(device)
    except Exception as e:
        device = torch.device("cpu"); res["device_error"] = str(e)
    torch.manual_seed(0)
    m = L1GPT().to(device); res["params"] = sum(p.numel() for p in m.parameters())
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    ids = torch.randint(0, 4096, (16, 256)).to(device)
    times = []
    for i in range(5):
        t0 = time.perf_counter()
        loss = F.cross_entropy(m(ids)[:, :-1, :].reshape(-1, 4096), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        times.append(round(time.perf_counter() - t0, 3))
        if i == 0: res["loss0"] = round(float(loss), 3)
    res["step_seconds"] = times
    res["median_step"] = sorted(times)[len(times) // 2]
    res["passed_smoke"] = bool(res["params"] > 5_000_000 and res["median_step"] < 30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
