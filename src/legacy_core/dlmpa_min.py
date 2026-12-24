# -*- coding: utf-8 -*-
"""DLMPA-min：一个块栈、4模态 token、内部记忆状态 M、记忆生成低秩动态权重 ΔW、write gate；单目标 CE。
只验证 fast path（无离散 write head / 慢循环），不冒充全架构。"""
import json, math, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v51_e3l_mixed12 import get_protos

OUT = os.path.join(HERE, "dlmpa_min_results.json")
V, D, LAYERS, HEADS, FF, RANK, MAXLEN = 512, 128, 2, 4, 256, 4, 128
WRITE, QUERY, PAD = 250, 251, 252; LB = 240
STEPS, BATCH, LR = 1500, 32, 1e-3
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["full", "no_delta", "no_mem"]


def load_protos():
    P9 = get_protos()
    P = [list(P9[0][0]), list(P9[3][0]), list(P9[6][0])]  # text, image, audio from E3
    vc = json.load(open(os.path.join(ROOT, "教材", "扩展", "v10", "video_cards.json"), encoding="utf-8"))["cards"][0]
    P.append([400 + int(t) for t in vc["tokens"][:64]])   # video: v10 4x4x4 tokens -> 400..407
    return P


P = load_protos()


def make_batch(n, gen):
    x1, x2, ys = [], [], []
    for _ in range(n):
        perm = torch.randperm(4, generator=gen).tolist()
        s1 = [WRITE]
        for m in range(4):
            s1 += P[m] + [LB + perm[m]]
        q = int(torch.randint(0, 4, (1,), generator=gen))
        s2 = [QUERY] + P[q]
        x1.append(s1); x2.append(s2); ys.append(LB + perm[q])
    L1 = max(len(a) for a in x1); L2 = max(len(a) for a in x2)
    X1 = torch.full((n, L1), PAD, dtype=torch.long); X2 = torch.full((n, L2), PAD, dtype=torch.long)
    for i, (a, b) in enumerate(zip(x1, x2)):
        X1[i, :len(a)] = torch.tensor(a); X2[i, :len(b)] = torch.tensor(b)
    return X1, X2, torch.tensor(ys, dtype=torch.long)


class DLMPABlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D); self.qkv = nn.Linear(D, 3 * D); self.out = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D)
        self.mq = nn.Linear(D, D); self.mk = nn.Linear(D, D); self.mv = nn.Linear(D, D)
        self.mo = nn.Linear(D, D); self.mg = nn.Linear(2 * D, D)
        self.ln3 = nn.LayerNorm(D)
        self.w1 = nn.Linear(D, FF); self.w2 = nn.Linear(FF, D); self.act = nn.GELU()
        self.hyper_u = nn.Linear(D, FF * RANK); self.hyper_v = nn.Linear(D, D * RANK)
        self.wgate = nn.Linear(D, D); self.wproj = nn.Linear(D, D)

    def forward(self, h, M=None, use_mem=True, use_delta=True):
        B, T, _ = h.shape; dh = D // HEADS
        x = self.ln1(h)
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, HEADS, dh).transpose(1, 2); k = k.view(B, T, HEADS, dh).transpose(1, 2); v = v.view(B, T, HEADS, dh).transpose(1, 2)
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device="cpu"), diagonal=1).to(h.device)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        att = torch.softmax(scores.masked_fill(mask, -1e9), -1)
        o = (att @ v).transpose(1, 2).reshape(B, T, D)
        h = h + self.out(o)

        if use_mem and M is not None:
            Bm, Lm, _ = M.shape
            qm = self.mq(self.ln2(h)).view(B, T, HEADS, dh).transpose(1, 2)
            km = self.mk(M).view(B, Lm, HEADS, dh).transpose(1, 2)
            vm = self.mv(M).view(B, Lm, HEADS, dh).transpose(1, 2)
            am = torch.softmax(qm @ km.transpose(-2, -1) / math.sqrt(dh), -1)
            r = (am @ vm).transpose(1, 2).reshape(B, T, D)
            gate = torch.sigmoid(self.mg(torch.cat([h, r], -1)))
            h = h + gate * self.mo(r)
            if use_delta:
                pool = r.mean(1)
                U = self.hyper_u(pool).view(B, FF, RANK); Vv = self.hyper_v(pool).view(B, D, RANK)
                W1d = self.w1.weight.unsqueeze(0) + torch.matmul(U, Vv.transpose(1, 2))
                ff = self.act(torch.bmm(self.ln3(h), W1d.transpose(1, 2)) + self.w1.bias) @ self.w2.weight.t() + self.w2.bias
            else:
                ff = self.act(self.w1(self.ln3(h))) @ self.w2.weight.t() + self.w2.bias
        else:
            ff = self.act(self.w1(self.ln3(h))) @ self.w2.weight.t() + self.w2.bias
        h = h + ff
        g = torch.sigmoid(self.wgate(h))
        M_new = g * self.wproj(h)
        return h, M_new


class DLMPAModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(MAXLEN, D)
        self.blocks = nn.ModuleList([DLMPABlock() for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)

    def encode(self, ids):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        mems = []
        for b in self.blocks:
            h, M = b(h, None, use_mem=False, use_delta=False)
            mems.append(M)
        return h, mems

    def answer(self, ids, mems, use_mem=True, use_delta=True):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for b, M in zip(self.blocks, mems):
            h, _ = b(h, M if use_mem else None, use_mem=use_mem, use_delta=use_delta)
        return self.head(h[:, -1])


def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    with torch.no_grad():
        for _ in range(0, n, 64):
            X1, X2, Y = make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
            _, mems = m.encode(X1)
            pred = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta).argmax(-1)
            ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train_one(variant, seed, device):
    torch.manual_seed(seed)
    m = DLMPAModel().to(device)
    m.use_mem = variant != "no_mem"; m.use_delta = variant == "full"
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        _, mems = m.encode(X1)
        logits = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print(variant, seed, "step", step, "loss", round(losses[-1], 4), round(time.time() - t0, 1), flush=True)
    acc = evaluate(m, device)
    return {"variant": variant, "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4), "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-min fast-path prototype: one block stack, 4 modality tokens, internal M, memory-read -> low-rank dynamic FFN weights; no discrete write head/slow loop yet; toy; NOT AGI/LLM",
           "pre_registration": "DLMPA-min-预注册-20261221.md", "device": str(device),
           "params": sum(p.numel() for p in DLMPAModel().parameters()), "steps": STEPS, "batch": BATCH, "lr": LR,
           "seeds": SEEDS, "runs": {v: [] for v in VARIANTS}, "task": "4 modality keys -> labels; stage1 facts, stage2 query key with facts hidden"}
    for v in VARIANTS:
        for s in SEEDS:
            r = train_one(v, s, device); res["runs"][v].append(r)
            print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    means = {v: round(sum(r["acc"] for r in res["runs"][v]) / len(SEEDS), 4) for v in VARIANTS}
    res["means"] = means
    res["gate_rows"] = []
    for i, s in enumerate(SEEDS):
        full = res["runs"]["full"][i]["acc"]; nd = res["runs"]["no_delta"][i]["acc"]; nm = res["runs"]["no_mem"][i]["acc"]
        res["gate_rows"].append({"seed": s, "full": full, "no_delta": nd, "no_mem": nm,
                                 "full_minus_no_delta": round(full - nd, 4),
                                 "passed_seed": bool(full >= 0.80 and nm <= 0.35 and full - nd >= 0.10)})
    res["passed_prereg"] = bool(all(r["passed_seed"] for r in res["gate_rows"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"means": means, "gate_rows": res["gate_rows"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
