# -*- coding: utf-8 -*-
"""DLMPA-R9: context baseline on the R7b raw-asset randomized-label task.
Same DLMPA backbone, internal M and fast ΔW disabled (use_mem=False, use_delta=False),
stage1 examples and query concatenated in one sequence; all parameters trainable.
Pre-registered: DLMPA-R9-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min as DM
import dlmpa_r7b_real as R7B

OUT = os.path.join(HERE, "dlmpa_r9_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 2000, 16, 1e-3


def concat_context(X1, X2):
    # X1/X2 padded batch; join each row's non-PAD prefix + non-PAD query prefix
    out = []
    for a, b in zip(X1, X2):
        la = int((a != DM.PAD).sum()); lb = int((b != DM.PAD).sum())
        out.append(torch.cat([a[:la], b[:lb]], 0))
    L = max(x.numel() for x in out)
    X = torch.full((len(out), L), DM.PAD, dtype=torch.long)
    for i, x in enumerate(out): X[i, :x.numel()] = x
    return X


def forward_context(model, X):
    h = model.tok(X) + model.pos(torch.arange(X.shape[1], device=X.device))[None]
    for block in model.blocks:
        h, _ = block(h, None, use_mem=False, use_delta=False)
    mask = (X != DM.PAD); last = mask.float().cumsum(1).argmax(1)
    return model.head(h[torch.arange(h.shape[0], device=h.device), last])


@torch.no_grad()
def evaluate(model, device, seed=9999, n=512):
    model.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R7B.make_batch(64, g); X = concat_context(X1, X2).to(device); Y = Y.to(device)
        pred = forward_context(model, X).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train(seed, device):
    torch.manual_seed(seed)
    model = DM.DLMPAModel().to(device)
    for p in model.parameters(): p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R7B.make_batch(BATCH, g)
        X = concat_context(X1, X2).to(device); Y = Y.to(device)
        loss = F.cross_entropy(forward_context(model, X), Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("context", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(model, device)
    return {"variant": "context", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R9 context baseline (no internal M/fast ΔW), R7b raw-asset task; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R9-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
