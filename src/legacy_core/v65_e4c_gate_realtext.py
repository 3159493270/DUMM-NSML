# -*- coding: utf-8 -*-
"""E4c/E5i：MemoryReadGate 接真实文本随机位置检索（DirectML）。"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from l1_char_lm import L1CharGPT
from e4_memory_adapter import MemoryReadGate
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v65_e4c_results.json")
QUERY = 76; MLEN = 32; QLEN = 16


class L1MemoryTask(L1CharGPT):
    def __init__(self):
        super().__init__(); self.mem_gate = MemoryReadGate(256)
    def hidden(self, ids):
        dev = ids.device; B, L = ids.shape
        h = self.tok(ids) + self.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return h
    def forward_mem(self, qids, mem_ids):
        h = self.hidden(qids)              # query 序列
        m = self.tok(mem_ids)              # memory token embeddings
        out, g, att = self.mem_gate(h, m)
        return self.head(out), g, att


def make_ep(arr, s, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [QUERY] + q, mem, y


def run(variant, seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    starts = list(range(0, split - MLEN, 8)); vstarts = list(range(split, len(arr) - MLEN, 64))
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception:
        device = torch.device("cpu")
    m = L1MemoryTask().to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-4); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(500):
        qs, ms, ys = [], [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, mem, y = make_ep(arr, s, variant, g); qs.append(a); ms.append(mem); ys.append(y)
        Q = torch.tensor(qs).to(device); M = torch.tensor(ms).to(device)
        logits, _, _ = m.forward_mem(Q, M)
        loss = F.cross_entropy(logits[:, -1, :], torch.tensor(ys).to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, mem, y = make_ep(arr, s, variant, tg)
            logits, _, _ = m.forward_mem(torch.tensor([a]).to(device), torch.tensor([mem]).to(device))
            ok += int(int(logits[0, -1].argmax()) == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E4c MemoryReadGate real-text random-offset retrieval; not full E4/AGI", "runs": {}}
    t0 = time.perf_counter()
    for variant in ("full", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.70 and c <= 0.30)
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
