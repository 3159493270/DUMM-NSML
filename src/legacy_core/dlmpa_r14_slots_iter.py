# -*- coding: utf-8 -*-
"""DLMPA-R12: fixed-slot K=16 memory (bounded state) instead of full stage1-sequence M.
Same DLMPA backbone; stage1 writes K slots via learnable slot queries; stage2 reads only K slots.
Pre-registered: DLMPA-R12-预注册-20261221.md. Diagnostic; not full architecture proof."""
import json, math, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min as DM
import dlmpa_r10_context as R10

OUT = os.path.join(HERE, "dlmpa_r14_results.json")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["slot"]
STEPS, BATCH, LR, K = 2000, 16, 1e-3, 16
V, D, LAYERS, HEADS, FF, RANK = DM.V, DM.D, DM.LAYERS, DM.HEADS, DM.FF, DM.RANK


class SlotBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D); self.qkv = nn.Linear(D, 3 * D); self.out = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D)
        self.mq = nn.Linear(D, D); self.mk = nn.Linear(D, D); self.mv = nn.Linear(D, D)
        self.mo = nn.Linear(D, D); self.mg = nn.Linear(2 * D, D)
        self.ln3 = nn.LayerNorm(D); self.w1 = nn.Linear(D, FF); self.w2 = nn.Linear(FF, D); self.act = nn.GELU()
        self.hyper_u = nn.Linear(D, FF * RANK); self.hyper_v = nn.Linear(D, D * RANK)
        self.slot_q = nn.Parameter(torch.randn(K, D) * 0.02)
        self.slot_ln = nn.LayerNorm(D)

    def forward(self, h, M=None, use_mem=True, use_delta=False, write=False):
        B, T, _ = h.shape; dh = D // HEADS
        x = self.ln1(h); q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, HEADS, dh).transpose(1, 2); k = k.view(B, T, HEADS, dh).transpose(1, 2); v = v.view(B, T, HEADS, dh).transpose(1, 2)
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device="cpu"), diagonal=1).to(h.device)
        att = torch.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(dh)).masked_fill(mask, -1e9), -1)
        h = h + self.out((att @ v).transpose(1, 2).reshape(B, T, D))

        M_new = None
        if write:
            mx = self.ln2(h)  # [B,T,D]
            # 迭代 slot attention：K 槽先验 -> 每轮槽对 token 分配权重并聚合 -> LayerNorm
            slots = self.slot_q.unsqueeze(0).expand(B, K, D).clone()
            for _ in range(3):
                logits = torch.bmm(slots, mx.transpose(1, 2)) / math.sqrt(D)  # [B,K,T]
                att_slots = torch.softmax(logits, dim=1)  # 每个 token 在 K 槽上归一化
                updates = torch.bmm(att_slots, mx) / (att_slots.sum(-1, keepdim=True) + 1e-6)
                slots = self.slot_ln(slots + updates)
            M_new = slots

        if use_mem and M is not None:
            qm = self.mq(self.ln2(h)).view(B, T, HEADS, dh).transpose(1, 2)
            km = self.mk(M).view(B, K, HEADS, dh).transpose(1, 2)
            vm = self.mv(M).view(B, K, HEADS, dh).transpose(1, 2)
            am = torch.softmax(qm @ km.transpose(-2, -1) / math.sqrt(dh), -1)
            r = (am @ vm).transpose(1, 2).reshape(B, T, D)
            gate = torch.sigmoid(self.mg(torch.cat([h, r], -1)))
            h = h + gate * self.mo(r)
            if use_delta:
                pool = r.mean(1); U = self.hyper_u(pool).view(B, FF, RANK); Vv = self.hyper_v(pool).view(B, D, RANK)
                W1d = self.w1.weight.unsqueeze(0) + torch.matmul(U, Vv.transpose(1, 2))
                ff = self.act(torch.bmm(self.ln3(h), W1d.transpose(1, 2)) + self.w1.bias) @ self.w2.weight.t() + self.w2.bias
            else:
                ff = self.act(self.w1(self.ln3(h))) @ self.w2.weight.t() + self.w2.bias
        else:
            ff = self.act(self.w1(self.ln3(h))) @ self.w2.weight.t() + self.w2.bias
        return h + ff, M_new


class SlotModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(DM.MAXLEN, D)
        self.blocks = nn.ModuleList([SlotBlock() for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)

    def encode(self, ids):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        mems = []
        for b in self.blocks:
            h, M = b(h, None, use_mem=False, use_delta=False, write=True)
            mems.append(M)
        return mems

    def answer(self, ids, mems, use_mem=True, use_delta=False):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for b, M in zip(self.blocks, mems if mems is not None else [None] * len(self.blocks)):
            h, _ = b(h, M if use_mem else None, use_mem=use_mem, use_delta=use_delta, write=False)
        mask = (ids != DM.PAD); last = mask.float().cumsum(1).argmax(1)
        return self.head(h[torch.arange(h.shape[0], device=h.device), last])


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R10.make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train_one(variant, seed, device):
    torch.manual_seed(seed)
    m = SlotModel().to(device)
    m.use_mem = variant != "no_mem"; m.use_delta = variant == "slot_delta"
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R10.make_batch(BATCH, g)
        X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        logits = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print(variant, seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": variant, "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R14 fixed-slot K=16 iterative slot attention (3 rounds), slot only; raw-asset 6-class randomized-label task; diagnostic; not full architecture proof",
           "pre_registration": "DLMPA-R14-预注册-20261221.md", "device": str(device),
           "params": sum(p.numel() for p in SlotModel().parameters()), "K": K, "steps": STEPS,
           "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = train_one(v, s, device); res["runs"][v].append(r)
            print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        slot = res["runs"]["slot"][i]["acc"]
        rows.append({"seed": s, "slot": slot, "passed_seed": bool(slot >= .80)})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
