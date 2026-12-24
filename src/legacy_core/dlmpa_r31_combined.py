# -*- coding: utf-8 -*-
"""DLMPA-R31: integration smoke — R18 fixed two-slot memory + slow low-rank residual/head (no fast ΔW).
Base frozen; slow adapters train; R10 raw-asset 6-class randomized-label task; 1000 steps; 3 seeds; DML.
Pre-registered: DLMPA-R31-预注册-20261221.md. Diagnostic; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r18_twoslot as R18

OUT = os.path.join(HERE, "dlmpa_r31_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR, RANK = 1000, 16, 1e-3, 4
V, D, FF = R18.V, R18.D, R18.FF


class SlowSlotBlock(R18.SlotBlock):
    def __init__(self):
        super().__init__()
        self.slow_u = nn.Parameter(torch.zeros(D, RANK))
        self.slow_v = nn.Parameter(torch.randn(D, RANK) * 0.02)
    def forward(self, h, M=None, use_mem=True, use_delta=False, write=False):
        out, M_new = super().forward(h, M, use_mem=use_mem, use_delta=False, write=write)
        # 慢低秩 residual：固定槽 M + 慢 ΔW 共存；不启用 fast ΔW
        out = out + (out @ self.slow_v) @ self.slow_u.t()
        return out, M_new


class CombinedModel(R18.SlotModel):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([SlowSlotBlock() for _ in range(R18.LAYERS)])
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
        if step % 500 == 0: print("combined", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": "combined_slots_slow", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4), "elapsed_s": round(time.time() - t0, 1)}


def main():
    # DML slow-residual backward hits UnicodeDecodeError; small model, use CPU.
    device = torch.device("cpu")
    res = {"note": "DLMPA-R31 integration smoke fixed two-slot memory + slow low-rank residual/head, base frozen, no fast ΔW; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R31-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
