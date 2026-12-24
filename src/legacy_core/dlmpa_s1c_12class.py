# -*- coding: utf-8 -*-
"""DLMPA-S1c: harder 12-class split task (image/audio base classes split by sample parity).
StructuralMLP Hmax=256/start32/grow16/prune6, 3000 steps/phase, 3 seeds; fixed32 control; CPU.
Pre-registered: DLMPA-S1c-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r30_3mod as R30

OUT = os.path.join(HERE, "dlmpa_s1c_results.json")
SEEDS = [20261221, 20261222, 20261223]
PHASES = [260, 261, 262]
STEPS, BATCH, LR = 3000, 16, 1e-3
HMAX, H0, GROW_N, PRUNE_N = 256, 32, 16, 6
V, EMB, NCLS = 512, 32, 12

# 12 类：6 个基类（图0-2、音3-5）各按 item 序号奇偶分 2 子类；只取图/音，不要 text
TRAIN = {c: [] for c in range(NCLS)}; TEST = {c: [] for c in range(NCLS)}
for base in range(6):
    train_items = [(m, t) for (m, t) in R30.TRAIN[base] if m in (300, 301)]
    test_items = [(m, t) for (m, t) in R30.TEST[base] if m in (300, 301)]
    for parity in (0, 1):
        c = 2 * base + parity
        TRAIN[c] = train_items[parity::2]
        TEST[c] = test_items[parity::2]


def make_batch(phase_map, phase_ids, n, gen):
    xs, ys = [], []
    for _ in range(n):
        cls = int(torch.randint(0, NCLS, (1,), generator=gen))
        mod, toks = TRAIN[cls][int(torch.randint(0, len(TRAIN[cls]), (1,), generator=gen))]
        ph = int(torch.randint(0, len(phase_ids), (1,), generator=gen))
        xs.append([mod] + list(toks)[:16] + [phase_ids[ph]]); ys.append(phase_map[ph][cls])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class MemoryPlasticityRegion(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("utility", torch.zeros(HMAX))
        self.register_buffer("active", torch.zeros(HMAX, dtype=torch.bool))
        self.active[:H0] = True
        self.grow_events = 0; self.prune_events = 0
    def active_synapses(self): return int(self.active.sum().item()) * (EMB + NCLS)
    def grow(self, W1, W2):
        inactive = (~self.active).nonzero(as_tuple=False).flatten()
        if inactive.numel() == 0: return 0
        take = inactive[:GROW_N]
        with torch.no_grad():
            self.active[take] = True
            W1.weight[take] = torch.randn_like(W1.weight[take]) * 0.02
            W1.bias[take] = 0
            W2.weight[:, take] = torch.randn_like(W2.weight[:, take]) * 0.02
        self.grow_events += int(take.numel()); return int(take.numel())
    def prune(self, W1, W2):
        active_idx = self.active.nonzero(as_tuple=False).flatten()
        if active_idx.numel() <= H0: return 0
        take = active_idx[torch.argsort(self.utility[active_idx])[:PRUNE_N]]
        with torch.no_grad():
            self.active[take] = False
            W1.weight[take] = 0; W1.bias[take] = 0; W2.weight[:, take] = 0
        self.prune_events += int(take.numel()); return int(take.numel())
    def observe(self, h, W2):
        with torch.no_grad():
            utility = (h.abs().mean(0) * W2.weight.abs().mean(0)).cpu()
            self.utility.mul_(0.9).add_(utility, alpha=0.1)


class StructuralMLP(nn.Module):
    def __init__(self, plastic=True):
        super().__init__()
        self.emb = nn.Embedding(V, EMB)
        self.W1 = nn.Linear(EMB, HMAX)
        self.W2 = nn.Linear(HMAX, NCLS)
        self.plastic = plastic
        self.region = MemoryPlasticityRegion()
    def forward(self, ids):
        x = self.emb(ids).mean(1)
        h = F.relu(self.W1(x)) * self.region.active.float()
        return self.W2(h), h
    def grow(self): return self.region.grow(self.W1, self.W2) if self.plastic else 0
    def prune(self): return self.region.prune(self.W1, self.W2) if self.plastic else 0
    def observe(self, h): self.region.observe(h, self.W2)


@torch.no_grad()
def eval_phase(m, phase_id, mapping, device):
    m.eval(); ok = 0; tot = 0
    for cls in range(NCLS):
        for mod, toks in TEST[cls]:
            x = torch.tensor([[mod] + list(toks)[:16] + [phase_id]], dtype=torch.long, device=device)
            pred = int(m(x)[0][0].argmax())
            ok += int(pred == mapping[cls]); tot += 1
    return round(ok / tot, 4)


def run(seed, plastic, device):
    torch.manual_seed(seed)
    m = StructuralMLP(plastic=plastic).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    maps = [torch.randperm(NCLS, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    hist = []
    for pi, (pid, mapping) in enumerate(zip(PHASES, maps)):
        gen = torch.Generator().manual_seed(seed + 5000 + pi)
        Xp, Yp = make_batch([mapping], [pid], 64, gen); Xp = Xp.to(device); Yp = Yp.to(device)
        m.eval()
        with torch.no_grad(): pre_loss = float(F.cross_entropy(m(Xp)[0], Yp))
        if plastic and pre_loss > .05: m.grow()
        m.train()
        for step in range(STEPS):
            gen = torch.Generator().manual_seed(seed + 100000 * pi + step)
            if pi > 0:
                Xc, Yc = make_batch([mapping], [pid], BATCH // 2, gen)
                old = torch.randint(0, pi, (1,), generator=torch.Generator().manual_seed(seed + 200000 + step)).item()
                Xo, Yo = make_batch([maps[old]], [PHASES[old]], BATCH // 2, gen)
                X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
            else:
                X, Y = make_batch([mapping], [pid], BATCH, gen); X = X.to(device); Y = Y.to(device)
            logits, h = m(X)
            loss = F.cross_entropy(logits, Y)
            opt.zero_grad(); loss.backward(); opt.step(); m.observe(h.detach())
        if plastic: m.prune()
        m.eval()
        hist.append({"phase": pi + 1, "pre_loss": round(pre_loss, 4),
                     "active_neurons": int(m.region.active.sum().item()),
                     "acc_after": [eval_phase(m, PHASES[j], maps[j], device) for j in range(3)]})
    final = [eval_phase(m, PHASES[j], maps[j], device) for j in range(3)]
    return {"seed": seed, "plastic": plastic, "history": hist, "abc": final,
            "mean_ABC": round(sum(final) / 3, 4), "grow_events": m.region.grow_events,
            "prune_events": m.region.prune_events,
            "final_active_neurons": int(m.region.active.sum().item()),
            "final_active_synapses": m.region.active_synapses()}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-S1c harder 12-class (image/audio sample-parity split) structural plasticity test; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-S1c-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "H_max": HMAX, "H_start": H0, "NCLS": NCLS,
           "seeds": SEEDS, "runs": {"plastic": [], "fixed32": []}}
    for kind, plastic in (("plastic", True), ("fixed32", False)):
        for s in SEEDS:
            r = run(s, plastic, device); res["runs"][kind].append(r)
            print("DONE", kind, s, {k: r[k] for k in ("mean_ABC", "grow_events", "prune_events", "final_active_neurons")}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        p = res["runs"]["plastic"][i]; f = res["runs"]["fixed32"][i]
        ok = bool(p["grow_events"] > 0 and p["prune_events"] > 0 and p["final_active_neurons"] > H0
                  and p["mean_ABC"] >= .60 and p["mean_ABC"] >= f["mean_ABC"] + .05)
        rows.append({"seed": s, "plastic_mean_ABC": p["mean_ABC"], "fixed32_mean_ABC": f["mean_ABC"],
                     "grow": p["grow_events"], "prune": p["prune_events"],
                     "final_active_neurons": p["final_active_neurons"],
                     "final_active_synapses": p["final_active_synapses"], "passed_seed": ok})
    res["gate_rows"] = rows
    res["ceiling_still"] = bool(all(f["mean_ABC"] >= .95 for f in res["runs"]["fixed32"]))
    res["passed_prereg"] = bool((not res["ceiling_still"]) and all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "ceiling_still": res["ceiling_still"],
                                "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
