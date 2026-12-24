# -*- coding: utf-8 -*-
"""E4b：把 MemoryReadGate 接到 L1 尺寸（约 5M）字符 Transformer 上的最小回归。"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from l1_char_lm import L1CharGPT
from e4_memory_adapter import MemoryReadGate

OUT = os.path.join(HERE, "e4_l1_regression_results.json")


class L1MemoryGPT(L1CharGPT):
    def __init__(self):
        super().__init__(); self.mem_gate = MemoryReadGate(256)
    def hidden(self, ids):
        dev = ids.device; B, L = ids.shape
        h = self.tok(ids) + self.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return h
    def mem_forward(self, ids, mem_ids):
        h = self.hidden(ids); m = self.tok(mem_ids)
        out, g, att = self.mem_gate(h, m)
        return self.head(out), out, g, att


def main():
    torch.manual_seed(0)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception:
        device = torch.device("cpu")
    m = L1MemoryGPT().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    ids = torch.randint(0, 75, (2, 64)).to(device)
    mem_ids = torch.randint(0, 75, (2, 8)).to(device)
    t0 = time.perf_counter(); out, hidden, g, att = m.mem_forward(ids, mem_ids)
    loss = out.mean(); loss.backward(); opt.step()
    res = {"note": "E4b MemoryReadGate on L1-size 4.9M char transformer; regression only; not trained task/AGI",
           "device": str(device), "params": sum(p.numel() for p in m.parameters()),
           "logits_shape": list(out.shape), "hidden_shape": list(hidden.shape),
           "gate_shape": list(g.shape), "att_shape": list(att.shape),
           "step_seconds": round(time.perf_counter() - t0, 3),
           "passed": bool(out.shape == (2, 64, 256) and g.shape == (2, 64, 1) and att.shape == (2, 64, 8))}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
