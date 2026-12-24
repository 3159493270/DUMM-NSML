# -*- coding: utf-8 -*-
"""DLMPA-R19: oracle class-index read from R18 two-slot K=12 fixed memory.
Stage1 same 6 examples/two slots; stage2 only [QUERY, 400+class_index] (oracle index, no raw query features).
Pre-registered: DLMPA-R19-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r18_twoslot as R18

OUT = os.path.join(HERE, "dlmpa_r19_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 1500, 16, 1e-3
LB = R18.DM.LB
WRITE, QUERY, PAD = R18.DM.WRITE, R18.DM.QUERY, R18.DM.PAD


def make_batch(n, gen):
    x1s, x2s, ys = [], [], []
    for _ in range(n):
        perm = torch.randperm(6, generator=gen).tolist()
        s1 = [WRITE]
        for cls in range(6):
            mod, toks = R18.R10.TRAIN[cls][int(torch.randint(0, len(R18.R10.TRAIN[cls]), (1,), generator=gen))]
            s1 += [mod] + toks + [LB + perm[cls]]
        qcls = int(torch.randint(0, 6, (1,), generator=gen))
        # oracle: 只给类别索引（400+qcls），不给 query 的原始 token
        x1s.append(s1); x2s.append([QUERY, 400 + qcls]); ys.append(LB + perm[qcls])
    L1 = max(len(a) for a in x1s); L2 = max(len(a) for a in x2s)
    X1 = torch.full((n, L1), PAD, dtype=torch.long); X2 = torch.full((n, L2), PAD, dtype=torch.long)
    for i, (a, b) in enumerate(zip(x1s, x2s)):
        X1[i, :len(a)] = torch.tensor(a); X2[i, :len(b)] = torch.tensor(b)
    return X1, X2, torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=m.use_mem, use_delta=False).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train(seed, device):
    torch.manual_seed(seed)
    m = R18.SlotModel().to(device); m.use_mem = True; m.use_delta = False
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        loss = F.cross_entropy(m.answer(X2, mems, use_mem=True, use_delta=False), Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("oracle_read", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": "oracle_index_read", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R19 oracle class-index read from two-slot K=12 memory; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R19-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
