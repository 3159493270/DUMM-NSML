# -*- coding: utf-8 -*-
"""native_gate1_abcd.py: pre-registered Gate 1 — A field reader vs B ordinary context
(full 256-token field in GRU context, no 64 cap) vs C no memory vs D fixed-mapping
parametric control. 128 random key->value pairs; 3 seeds; no comments posted."""
import json, os, sys, random, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_field_addressable as FA
from native_field_addressable import FieldDynAddressable

OUT = os.path.join(HERE, "native_gate1_results.json")
SEEDS = [20261221, 20261222, 20261223]
N = 128; BQ = 8; STEPS = 1500; EVAL_EP = 200
TRAIN_KEYS = 96


def episode(gen):
    keys = torch.arange(N, dtype=torch.long)
    vals = torch.randperm(N, generator=gen) + N
    field = torch.stack([keys, vals], dim=1).reshape(-1)
    qis = torch.randint(0, N, (BQ,), generator=gen)
    qkeys = keys[qis]
    targets = vals[qis] - N
    return field, qkeys, targets


def train_A(seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 11)
    m = FieldDynAddressable(); m.train(); opt = torch.optim.Adam(m.parameters(), lr=3e-3); losses = []
    for step in range(1, STEPS + 1):
        field, qkeys, targets = episode(g); m.field_ids = field
        ls = []
        for j in range(BQ):
            lg = m._op_slots(qkeys[j][None], mem_on=True, use_slots=True)[-1]
            ls.append(F.cross_entropy(lg[N:2 * N][None], targets[j][None]))
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
    return m, losses


def train_ctx(seed, use_field=True, fixed=False):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 11)
    m = FieldDynAddressable(); m.train(); opt = torch.optim.Adam(m.parameters(), lr=3e-3); losses = []
    fixed_vals = torch.randperm(N, generator=g) + N
    for step in range(1, STEPS + 1):
        if fixed:
            qis = torch.randint(0, TRAIN_KEYS, (BQ,), generator=g)
            qkeys = qis
            targets = fixed_vals[qis] - N
            field = None
        else:
            field, qkeys, targets = episode(g)
        inp = torch.cat([field, qkeys], 0) if use_field else qkeys
        logits = m._op(inp)[-BQ:]
        loss = F.cross_entropy(logits[:, N:2 * N], targets)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
    if fixed:
        m._fixed_vals = fixed_vals
    return m, losses


def eval_A(m, seed):
    g = torch.Generator().manual_seed(seed + 99)
    full = off = 0; total = 0
    with torch.no_grad():
        for _ in range(EVAL_EP):
            field, qkeys, targets = episode(g); m.field_ids = field
            for j in range(BQ):
                lg = m._op_slots(qkeys[j][None], True, True)[-1]
                if int(torch.argmax(lg[N:2 * N])) == int(targets[j]): full += 1
                lg = m._op_slots(qkeys[j][None], True, False)[-1]
                if int(torch.argmax(lg[N:2 * N])) == int(targets[j]): off += 1
                total += 1
    return round(full / total, 4), round(off / total, 4)


def eval_ctx(m, seed, use_field=True, fixed=False):
    g = torch.Generator().manual_seed(seed + 99); vals = getattr(m, "_fixed_vals", None); ex = 0; total = 0
    with torch.no_grad():
        for _ in range(EVAL_EP):
            if fixed:
                qkeys = torch.randint(TRAIN_KEYS, N, (BQ,), generator=g)
                targets = vals[qkeys] - N
                inp = qkeys
            else:
                field, qkeys, targets = episode(g)
                inp = torch.cat([field, qkeys], 0) if use_field else qkeys
            logits = m._op(inp)[-BQ:]
            pred = torch.argmax(logits[:, N:2 * N], dim=-1)
            ex += int((pred == targets).sum()); total += BQ
    return round(ex / total, 4)


def main():
    res = {"note": "Gate 1 pre-registered; A field reader vs B full-context (256 tokens, no 64 cap) vs C no memory vs D fixed-mapping; no comments posted",
           "task": {"pairs": N, "queries_per_episode": BQ, "steps": STEPS, "eval_episodes": EVAL_EP, "chance": round(1 / N, 4)},
           "seeds": SEEDS, "runs": []}
    for seed in SEEDS:
        t0 = time.time()
        mA, la = train_A(seed); a_full, a_off = eval_A(mA, seed)
        mB, lb = train_ctx(seed, use_field=True, fixed=False); b = eval_ctx(mB, seed, True, False)
        mC, lc = train_ctx(seed, use_field=False, fixed=False); c = eval_ctx(mC, seed, False, False)
        mD, ld = train_ctx(seed, use_field=False, fixed=True); d = eval_ctx(mD, seed, False, True)
        row = {"seed": seed, "A_full": a_full, "A_memoff": a_off, "B_context": b, "C_nomem": c, "D_parametric_heldout": d,
               "params": sum(p.numel() for p in mA.parameters()), "active_A": int(mA.dyn_active.sum()),
               "loss_A_last100": round(sum(la[-100:]) / 100, 4), "loss_B_last100": round(sum(lb[-100:]) / 100, 4),
               "loss_C_last100": round(sum(lc[-100:]) / 100, 4), "loss_D_last100": round(sum(ld[-100:]) / 100, 4),
               "elapsed_s": round(time.time() - t0, 1)}
        res["runs"].append(row); print("SEED", seed, row, flush=True)
    def vals(k): return [r[k] for r in res["runs"]]
    res["summary"] = {k: {"mean": round(sum(vals(k)) / 3, 4),
                          "std": round((sum((x - sum(vals(k)) / 3) ** 2 for x in vals(k)) / 3) ** 0.5, 4)} for k in
                      ("A_full", "A_memoff", "B_context", "C_nomem", "D_parametric_heldout")}
    res["passed_prereg"] = bool(res["summary"]["A_full"]["mean"] >= .75 and
                                res["summary"]["A_full"]["mean"] >= res["summary"]["B_context"]["mean"] + .10 and
                                res["summary"]["A_full"]["mean"] >= res["summary"]["C_nomem"]["mean"] + .20 and
                                res["summary"]["A_full"]["mean"] - res["summary"]["A_memoff"]["mean"] >= .10)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"summary": res["summary"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
