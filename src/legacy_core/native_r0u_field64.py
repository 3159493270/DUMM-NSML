# -*- coding: utf-8 -*-
"""native_r0u_field64.py: R0u — harder field recall (64 values) full vs no_dyn, from r200;
tests whether dynamic neurons help at higher memory load. No comment writes."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r0u_field64_results.json")
BASE = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")
VALS = list(range(10, 74)); VI = torch.tensor(VALS); SEED = 20261221; STEPS = 800


def fseq(v): return [N.TAG_TEXT] + list("记".encode("utf-8")) + [int(v), N.EOS]
def qseq(): return [N.TAG_TEXT] + list("这是几".encode("utf-8"))


def logits_full(m, v):
    m.field_ids = torch.tensor(fseq(v), dtype=torch.long)
    inp = torch.cat([m._ctx(True), torch.tensor(qseq(), dtype=torch.long)], 0)
    return m._op(inp)[-1][VI]


def logits_off(m):
    m.field_ids = torch.zeros(0, dtype=torch.long)
    return m._op(torch.tensor(qseq(), dtype=torch.long))[-1][VI]


def run(mode):
    torch.manual_seed(SEED); random.seed(SEED); rng = random.Random(SEED)
    m, _ = T.load_dyn(BASE); m.train()
    if mode == "no_dyn":
        with torch.no_grad(): m.dyn_active.zero_()
        m._plastic_update = lambda err: None
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; losses = []
    for step in range(1, STEPS + 1):
        v = rng.choice(VALS); y = torch.tensor([VALS.index(v)])
        loss = F.cross_entropy(logits_full(m, v)[None], y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
    m.eval()
    with torch.no_grad():
        full = sum(int(int(logits_full(m, v).argmax()) == VALS.index(v)) for v in VALS) / len(VALS)
        off = sum(int(int(logits_off(m).argmax()) == VALS.index(v)) for v in VALS) / len(VALS)
    return {"mode": mode, "full_acc": round(full, 4), "memoff_acc": round(off, 4),
            "loss_last100": round(sum(losses[-100:]) / 100, 4), "active": int(m.dyn_active.sum()),
            "grow": m.grow_events, "prune": m.prune_events}


def main():
    res = {"note": "R0u 64-value field recall full vs no_dyn from r200; no comments posted", "vals": len(VALS), "chance": round(1 / len(VALS), 4), "runs": {}}
    for mode in ("full", "no_dyn"):
        res["runs"][mode] = run(mode); print(mode, res["runs"][mode], flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
