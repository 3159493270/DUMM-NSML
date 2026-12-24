# -*- coding: utf-8 -*-
"""DLMPA-min2：同一块主干 + 慢速低秩 ΔW_slow；连续 A→B→C 映射；回放/无回放/冻结对照。
只测慢循环动态权重；fast path 已在 DLMPA-min1 测过；toy，不冒充全架构。"""
import json, math, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from dlmpa_min import P  # 4 模态 key 原型

OUT = os.path.join(HERE, "dlmpa_min2_results.json")
V, D, LAYERS, HEADS, FF, RANK, MAXLEN = 512, 128, 2, 4, 256, 4, 128
PHASES = [260, 261, 262]; LB = 240; PAD = 252
STEPS_PER_PHASE, BATCH, LR = 150, 16, 1e-3
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["full", "no_replay", "frozen"]


class SlowBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D); self.qkv = nn.Linear(D, 3 * D); self.out = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D); self.w1 = nn.Linear(D, FF); self.w2 = nn.Linear(FF, D); self.act = nn.GELU()
        self.slow_u = nn.Parameter(torch.zeros(FF, RANK)); self.slow_v = nn.Parameter(torch.randn(D, RANK) * 0.02)

    def forward(self, h):
        B, T, _ = h.shape; dh = D // HEADS
        x = self.ln1(h); q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, HEADS, dh).transpose(1, 2); k = k.view(B, T, HEADS, dh).transpose(1, 2); v = v.view(B, T, HEADS, dh).transpose(1, 2)
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device="cpu"), diagonal=1).to(h.device)
        att = torch.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(dh)).masked_fill(mask, -1e9), -1)
        h = h + self.out((att @ v).transpose(1, 2).reshape(B, T, D))
        x = self.ln2(h)
        base = self.w1(x)
        delta = torch.matmul(x, self.slow_v).matmul(self.slow_u.t()) if False else (x @ self.slow_v) @ self.slow_u.t()
        h = h + self.act(base + delta) @ self.w2.weight.t() + self.w2.bias
        return h


class DLMPA2Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(MAXLEN, D)
        self.blocks = nn.ModuleList([SlowBlock() for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
        self.head_slow_u = nn.Parameter(torch.zeros(V, RANK)); self.head_slow_v = nn.Parameter(torch.randn(D, RANK) * 0.02)

    def forward(self, ids):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for b in self.blocks: h = b(h)
        # batch 内 key 原型长度不同，必须取每条序列最后一个非 PAD token，不能取 h[:, -1]
        mask = (ids != PAD)
        last = mask.float().cumsum(1).argmax(1)
        x = h[torch.arange(h.shape[0], device=h.device), last]
        logits = x @ self.head.weight.t() + self.head.bias + (x @ self.head_slow_v) @ self.head_slow_u.t()
        return logits


def freeze_base(m):
    for n, p in m.named_parameters():
        p.requires_grad = ("slow" in n)


def slow_hash(m):
    h = 0
    for n, p in m.named_parameters():
        if "slow" in n: h = (h * 131 + hash(tuple(p.detach().cpu().reshape(-1).tolist()))) & ((1 << 64) - 1)
    return hex(h)


def make_batch(phase_map, phase_ids, n, gen):
    xs, ys = [], []
    for _ in range(n):
        k = int(torch.randint(0, len(P), (1,), generator=gen)); ph = int(torch.randint(0, len(phase_ids), (1,), generator=gen))
        pid = phase_ids[ph]; mapping = phase_map[ph]
        xs.append([pid] + P[k]); ys.append(LB + mapping[k])
    L = max(len(a) for a in xs)
    X = torch.full((n, L), PAD, dtype=torch.long)
    for i, a in enumerate(xs): X[i, :len(a)] = torch.tensor(a)
    return X, torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def eval_phase(m, phase_id, mapping, device, n=64):
    m.eval(); g = torch.Generator().manual_seed(9000 + phase_id); ok = 0
    for _ in range(n):
        k = int(torch.randint(0, 4, (1,), generator=g))
        x = torch.tensor([[phase_id] + P[k]], dtype=torch.long).to(device)
        pred = int(m(x)[0].argmax()); ok += int(pred == LB + mapping[k])
    return round(ok / n, 4)


def run(variant, seed, device):
    torch.manual_seed(seed)
    m = DLMPA2Model().to(device); freeze_base(m); m.eval()
    if variant != "frozen":
        opt = torch.optim.Adam([p for n, p in m.named_parameters() if p.requires_grad], lr=LR)
    else:
        opt = None
    g = torch.Generator().manual_seed(seed + 7)
    # 每阶段固定随机置换（4 类）
    maps = [torch.randperm(4, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    hist = []; hashes = []
    for pi, (pid, mapping) in enumerate(zip(PHASES, maps)):
        if variant != "frozen":
            m.train(); t0 = time.time()
            for step in range(STEPS_PER_PHASE):
                if variant == "full" and pi > 0:
                    Xc, Yc = make_batch([mapping], [pid], BATCH // 2, g)
                    old = torch.randint(0, pi, (1,), generator=g).item()
                    Xo, Yo = make_batch([maps[old]], [PHASES[old]], BATCH // 2, g)
                    L = max(Xc.shape[1], Xo.shape[1])
                    if Xc.shape[1] < L: Xc = F.pad(Xc, (0, L - Xc.shape[1]), value=PAD)
                    if Xo.shape[1] < L: Xo = F.pad(Xo, (0, L - Xo.shape[1]), value=PAD)
                    X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
                elif variant == "full" and pi == 0:
                    X, Y = make_batch([mapping], [pid], BATCH, g); X = X.to(device); Y = Y.to(device)
                else:
                    X, Y = make_batch([mapping], [pid], BATCH, g); X = X.to(device); Y = Y.to(device)
                loss = F.cross_entropy(m(X), Y)
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
        accs = [eval_phase(m, PHASES[j], maps[j], device) for j in range(3)]
        hist.append({"phase": pi + 1, "mapping": mapping, "acc_after": accs, "hash": slow_hash(m)})
        hashes.append(slow_hash(m))
    final = hist[-1]["acc_after"]
    return {"variant": variant, "seed": seed, "maps": maps, "history": hist, "final_ABC": final,
            "hash_changes": len(set(hashes)) >= 2, "hash_after_each_phase": hashes}


def main():
    # DML 在 slow-delta 反向触发 UnicodeDecodeError（驱动侧异常信息编码问题）；
    # 本原型小，改 CPU 跑，避免把设备错误当成结果。
    device = torch.device("cpu")
    res = {"note": "DLMPA-min2 slow-loop dynamic weights: same block stack, frozen base, slow low-rank delta, continual A/B/C mapping, replay/no_replay/frozen; toy; NOT AGI/LLM",
           "pre_registration": "DLMPA-min2-预注册-20261221.md", "device": str(device),
           "params": sum(p.numel() for p in DLMPA2Model().parameters()),
           "params_trainable": sum(p.numel() for n, p in DLMPA2Model().named_parameters() if "slow" in n),
           "steps_per_phase": STEPS_PER_PHASE, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = run(v, s, device); res["runs"][v].append(r)
            print("DONE", v, s, {"final_ABC": r["final_ABC"], "hash_changes": r["hash_changes"]}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        f = res["runs"]["full"][i]; nr = res["runs"]["no_replay"][i]; fr = res["runs"]["frozen"][i]
        fA, fB, fC = f["final_ABC"]; nA, nB, nC = nr["final_ABC"]; zA, zB, zC = fr["final_ABC"]
        ok = bool(fA >= .75 and fB >= .75 and fC >= .75 and min(nA, nB) <= .50 and min(zB, zC) <= .50 and f["hash_changes"])
        rows.append({"seed": s, "full_ABC": [fA, fB, fC], "no_replay_ABC": [nA, nB, nC],
                     "frozen_ABC": [zA, zB, zC], "full_hash_changes": f["hash_changes"], "passed_seed": ok})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
