# -*- coding: utf-8 -*-
"""DLMPA-R32: fixed two-slot memory + slow low-rank ΔW inside FFN pre-activation (R29-style), no fast ΔW.
Base frozen; slow FFN+head train; R10 raw-asset 6-class randomized-label task; 1000 steps; 3 seeds; CPU.
Pre-registered: DLMPA-R32-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, math, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r18_twoslot as R18

OUT = os.path.join(HERE, "dlmpa_r32_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR, RANK = 1000, 16, 1e-3, 4
V, D, FF, HEADS = R18.V, R18.D, R18.FF, R18.HEADS


class SlowFFNSlotBlock(R18.SlotBlock):
    def __init__(self):
        super().__init__()
        self.slow_u = nn.Parameter(torch.zeros(FF, RANK))
        self.slow_v = nn.Parameter(torch.randn(D, RANK) * 0.02)

    def forward(self, h, M=None, use_mem=True, use_delta=False, write=False):
        # 与 R18.SlotBlock 相同的 self-attn/memory read/write；只把慢 ΔW 放进 FFN pre-activation
        B, T, _ = h.shape; dh = D // HEADS
        x = self.ln1(h); q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, HEADS, dh).transpose(1, 2); k = k.view(B, T, HEADS, dh).transpose(1, 2); v = v.view(B, T, HEADS, dh).transpose(1, 2)
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device="cpu"), diagonal=1).to(h.device)
        att = torch.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(dh)).masked_fill(mask, -1e9), -1)
        h = h + self.out((att @ v).transpose(1, 2).reshape(B, T, D))

        M_new = None
        if write:
            mx = self.ln2(h)
            logits = (mx @ self.slot_q.t()) / math.sqrt(D)
            w = torch.softmax(logits, dim=1)
            M_new = torch.bmm(w.transpose(1, 2), mx)

        if use_mem and M is not None:
            K = M.shape[1]
            qm = self.mq(self.ln2(h)).view(B, T, HEADS, dh).transpose(1, 2)
            km = self.mk(M).view(B, K, HEADS, dh).transpose(1, 2)
            vm = self.mv(M).view(B, K, HEADS, dh).transpose(1, 2)
            am = torch.softmax(qm @ km.transpose(-2, -1) / math.sqrt(dh), -1)
            r = (am @ vm).transpose(1, 2).reshape(B, T, D)
            gate = torch.sigmoid(self.mg(torch.cat([h, r], -1)))
            h = h + gate * self.mo(r)

        x = self.ln3(h)
        pre = self.w1(x) + (x @ self.slow_v) @ self.slow_u.t()  # slow ΔW on FFN
        ff = self.act(pre) @ self.w2.weight.t() + self.w2.bias
        return h + ff, M_new


class CombinedModel(R18.SlotModel):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([SlowFFNSlotBlock() for _ in range(R18.LAYERS)])
        self.head_slow_u = nn.Parameter(torch.zeros(V, RANK))
        self.head_slow_v = nn.Parameter(torch.randn(D, RANK) * 0.02)
    def freeze_base(self):
        for n, p in self.named_parameters():
            p.requires_grad = ("slow" in n)
    def answer(self, ids, mems, use_mem=True, use_delta=False):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for b, M in zip(self.blocks, mems if mems is not None else [None] * len(self.blocks)):
            h, _ = b(h, M if use_mem else None, use_mem=use_mem, use_delta=False, write=False)
        mask = (ids != R18.DM.PAD); last = mask.float().cumsum(1).argmax(1)
        x = h[torch.arange(h.shape[0], device=h.device), last]
        return self.head(x) + (x @ self.head_slow_v) @ self.head_slow_u.t()


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R18.R10.make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=True, use_delta=False).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train(seed, device):
    torch.manual_seed(seed)
    m = CombinedModel().to(device); m.freeze_base(); m.train()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R18.R10.make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        loss = F.cross_entropy(m.answer(X2, mems, use_mem=True, use_delta=False), Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("ffn_slow", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": "combined_ffnslow", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    device = torch.device("cpu")  # slow FFN DML backward hits UnicodeDecodeError
    res = {"note": "DLMPA-R32 fixed two-slot memory + slow FFN pre-activation ΔW + head slow, base frozen, no fast ΔW; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R32-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
