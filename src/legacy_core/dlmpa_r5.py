# -*- coding: utf-8 -*-
"""DLMPA-R5: non-lookup hidden-XOR few-shot rule generalization, fast path.
Stage1 gives 4 (bit,modality,label) examples; stage2 query is an unseen (bit,modality) pair.
Pre-registered: DLMPA-R5-预注册-20261221.md. Toy; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min as DM

OUT = os.path.join(HERE, "dlmpa_r5_results.json")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["full", "no_delta", "no_mem"]
STEPS, BATCH, LR = 800, 32, 1e-3
# 4 modality representative tokens (single token each; same token ids as prototypes)
MOD = [DM.P[0][0], DM.P[1][0], DM.P[2][0], DM.P[3][0]]
WRITE, QUERY, PAD = DM.WRITE, DM.QUERY, DM.PAD
BIT = [200, 201]; LB = DM.LB


def make_batch(n, gen):
    x1s, x2s, ys = [], [], []
    for _ in range(n):
        r = int(torch.randint(0, 2, (1,), generator=gen))
        used = {0: [], 1: []}
        ex = []
        for bit in (0, 1):
            mods = torch.randperm(4, generator=gen).tolist()[:2]
            used[bit] = mods
            for m in mods:
                ex.append((bit, m, LB + (bit ^ r)))
        # unseen query pair
        qbit = int(torch.randint(0, 2, (1,), generator=gen))
        rem = [m for m in range(4) if m not in used[qbit]]
        qm = rem[int(torch.randint(0, len(rem), (1,), generator=gen))]
        s1 = [WRITE]
        for bit, m, lab in ex:
            s1 += [BIT[bit], MOD[m], lab]
        s2 = [QUERY, BIT[qbit], MOD[qm]]
        x1s.append(s1); x2s.append(s2); ys.append(LB + (qbit ^ r))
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
        _, mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train_one(variant, seed, device):
    torch.manual_seed(seed)
    m = DM.DLMPAModel().to(device)
    m.use_mem = variant != "no_mem"; m.use_delta = variant == "full"
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        _, mems = m.encode(X1)
        logits = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 400 == 0: print(variant, seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": variant, "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R5 non-lookup hidden-XOR few-shot rule, fast path; toy; not full architecture proof",
           "pre_registration": "DLMPA-R5-预注册-20261221.md", "device": str(device),
           "params": sum(p.numel() for p in DM.DLMPAModel().parameters()), "steps": STEPS, "batch": BATCH,
           "seeds": SEEDS, "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = train_one(v, s, device); res["runs"][v].append(r)
            print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        full = res["runs"]["full"][i]["acc"]; nd = res["runs"]["no_delta"][i]["acc"]; nm = res["runs"]["no_mem"][i]["acc"]
        rows.append({"seed": s, "full": full, "no_delta": nd, "no_mem": nm,
                     "full_minus_no_delta": round(full - nd, 4),
                     "passed_seed": bool(full >= .80 and nm <= .60 and full - nd >= .10)})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
