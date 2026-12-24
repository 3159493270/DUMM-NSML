# -*- coding: utf-8 -*-
"""DLMPA-R17: copy-style label write into K=6 slots + slot->label probe.
Slot content = hidden state at the label token (240..245) of each stage1 example; no mean.
Pre-registered: DLMPA-R17-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r15_segments as R15

OUT = os.path.join(HERE, "dlmpa_r17_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 1000, 16, 1e-4
V, D = R15.V, R15.D


def label_positions(ids):
    B, T = ids.shape
    pos = torch.empty(B, 6, dtype=torch.long)
    for i in range(B):
        ps = [j for j, t in enumerate(ids[i].tolist()) if 240 <= int(t) <= 245]
        if len(ps) != 6: raise RuntimeError(f"expected 6 labels, got {ps}")
        pos[i] = torch.tensor(ps)
    return pos


class LabelCopyModel(R15.SlotModel):
    def encode(self, ids):
        # 用 CPU 先拿 label 位置；槽内容=该位置隐状态，不做 mean
        pos = label_positions(ids.detach().cpu()).to(ids.device)
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        mems = []
        for b in self.blocks:
            h, _ = b(h, None, use_mem=False, use_delta=False, write=False)
            B = h.shape[0]
            M = h[torch.arange(B, device=h.device).unsqueeze(1), pos]  # [B,6,D]
            mems.append(M)
        return mems


def labels_from_pos(pos, ids_cpu):
    # ids_cpu not needed; pos gives label positions; get token values from X1?
    pass


@torch.no_grad()
def evaluate(model, head, device, seed=9999, n=512):
    model.eval(); head.eval(); g = torch.Generator().manual_seed(seed); ok = 0; tot = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R15.R10.make_batch(64, g)
        pos = label_positions(X1)
        y = torch.gather(X1, 1, pos) - 240  # 0..5
        X1 = X1.to(device); y = y.to(device)
        M = model.encode(X1)[-1]
        pred = head(M).argmax(-1)
        ok += int((pred == y).sum()); tot += y.numel()
    return round(ok / tot, 4)


def train(seed, device):
    torch.manual_seed(seed)
    model = LabelCopyModel().to(device)
    head = nn.Linear(D, V).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R15.R10.make_batch(BATCH, g)
        pos = label_positions(X1)
        y = torch.gather(X1, 1, pos) - 240
        X1 = X1.to(device); y = y.to(device)
        M = model.encode(X1)[-1]
        loss = F.cross_entropy(head(M).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("label_copy", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(model, head, device)
    return {"variant": "slot_label_copy", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R17 copy-style label write into K=6 slots + slot->label probe; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R17-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
