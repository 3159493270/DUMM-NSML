# -*- coding: utf-8 -*-
"""DLMPA-Razor2: same one-chain core as Razor1 but base operator H=8 (no_mem should drop).
Input token field -> operator -> NSML dynamic memory read -> logits -> confidence>=0.9 writeback -> output.
Real 3-modality A/B/C task; 3 seeds; CPU.
Pre-registered: DLMPA-Razor2-预注册-20261221.md. Core-chain capacity test; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r30_3mod as R30

OUT = os.path.join(HERE, "razor_core_r2_results.json")
SEEDS = [20261221, 20261222, 20261223]
PHASES = [260, 261, 262]
STEPS, BATCH, LR = 1000, 16, 1e-3
V, D, H, KMAX, CONF = 512, 32, 8, 64, 0.90
MIN_KEEP = 16
WRITE_PATIENCE = 50  # 每个 phase 最多写 50 个新神经元，避免瞬间灌满


def make_batch(phase_map, phase_ids, n, gen):
    xs, ys = [], []
    for _ in range(n):
        cls = int(torch.randint(0, 6, (1,), generator=gen))
        mod, toks = R30.TRAIN[cls][int(torch.randint(0, len(R30.TRAIN[cls]), (1,), generator=gen))]
        ph = int(torch.randint(0, len(phase_ids), (1,), generator=gen))
        xs.append([mod] + list(toks)[:16] + [phase_ids[ph]]); ys.append(phase_map[ph][cls])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class NSMLMemory(nn.Module):
    """统一记忆场：神经元 = key 突触(32) + value 突触(6)；动态生长/剪枝。"""
    def __init__(self):
        super().__init__()
        self.register_buffer("keys", torch.zeros(KMAX, D))
        self.register_buffer("values", torch.zeros(KMAX, 6))
        self.register_buffer("active", torch.zeros(KMAX, dtype=torch.bool))
        self.register_buffer("usage", torch.zeros(KMAX))
        self.grow_events = 0; self.prune_events = 0; self.writes = 0
        self.phase_writes = 0
    def active_synapses(self):
        return int(self.active.sum().item()) * (D + 6)
    def read(self, x):
        if not self.active.any(): return torch.zeros(x.shape[0], 6, device=x.device), torch.zeros(x.shape[0], device=x.device)
        idx = self.active.nonzero(as_tuple=False).flatten()
        keys = self.keys[idx]; vals = self.values[idx]
        sim = (x @ keys.t()) / (D ** 0.5)
        att = torch.softmax(sim, dim=-1)
        mem_logits = att @ vals
        # 高置信记忆读出强度（0..1）+ 记忆使用率
        self.usage[idx] += att.sum(0).detach()
        gate = torch.sigmoid((sim.max(dim=-1).values + 1.0))  # [B]
        return mem_logits, gate
    def write(self, x, pred, conf):
        # 只写高置信样本；每步最多写 1 个新神经元，保持慢速；写 key=x，value=onehot(预测)
        pid = (~self.active).nonzero(as_tuple=False).flatten()
        if pid.numel() == 0 or self.phase_writes >= WRITE_PATIENCE or x.shape[0] == 0:
            return 0
        # 取本批置信度最高的一个样本（模型自己的输出，不用标签）
        i = int(conf.argmax().item())
        slot = int(pid[0].item())
        with torch.no_grad():
            self.keys[slot] = x[i].detach(); self.values[slot] = 0
            self.values[slot, int(pred[i].item())] = 1.0
            self.active[slot] = True; self.usage[slot] = 0
        self.grow_events += 1; self.writes += 1; self.phase_writes += 1
        return 1
    def prune(self, n=2):
        idx = self.active.nonzero(as_tuple=False).flatten()
        if idx.numel() <= MIN_KEEP: return 0
        score = self.usage[idx]
        take = idx[torch.argsort(score)[:n]]
        with torch.no_grad():
            self.active[take] = False
            self.keys[take] = 0; self.values[take] = 0; self.usage[take] = 0
        self.prune_events += int(take.numel())
        return int(take.numel())


class RazorCore(nn.Module):
    def __init__(self, use_mem=True):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.base = nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, 6))
        self.mem = NSMLMemory()
        self.use_mem = use_mem
    def forward(self, ids, allow_write=False):
        x = self.emb(ids).mean(1)
        logits = self.base(x)
        if self.use_mem:
            mem_logits, gate = self.mem.read(x)
            logits = logits + gate.unsqueeze(-1) * mem_logits
        if allow_write and self.use_mem:
            p = torch.softmax(logits, -1); conf, pred = p.max(-1)
            self.mem.write(x, pred, conf)
        return logits, x


@torch.no_grad()
def evaluate(m, phase_id, mapping, device):
    m.eval(); ok = 0; tot = 0
    for cls in range(6):
        for mod, toks in R30.TEST[cls]:
            x = torch.tensor([[mod] + list(toks)[:16] + [phase_id]], dtype=torch.long, device=device)
            logits, _ = m(x); pred = int(logits[0].argmax())
            ok += int(pred == mapping[cls]); tot += 1
    return round(ok / tot, 4)


def run(seed, use_mem, device):
    torch.manual_seed(seed)
    m = RazorCore(use_mem=use_mem).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    maps = [torch.randperm(6, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    hist = []
    for pi, (pid, mapping) in enumerate(zip(PHASES, maps)):
        m.train(); m.mem.phase_writes = 0
        for step in range(STEPS):
            gen = torch.Generator().manual_seed(seed + 100000 * pi + step)
            if pi > 0:
                Xc, Yc = make_batch([mapping], [pid], BATCH // 2, gen)
                old = torch.randint(0, pi, (1,), generator=torch.Generator().manual_seed(seed + 200000 + step)).item()
                Xo, Yo = make_batch([maps[old]], [PHASES[old]], BATCH // 2, gen)
                X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
            else:
                X, Y = make_batch([mapping], [pid], BATCH, gen); X = X.to(device); Y = Y.to(device)
            logits, x = m(X, allow_write=False)
            loss = F.cross_entropy(logits, Y)
            opt.zero_grad(); loss.backward(); opt.step()
            # 用更新后的模型高置信输出写回（self-generated）
            with torch.no_grad():
                logits2, _ = m(X, allow_write=False)
                p = torch.softmax(logits2, -1); conf, pred = p.max(-1)
                high = conf >= CONF
                if high.any() and m.use_mem:
                    m.mem.write(x[high], pred[high], conf[high])
        if use_mem: m.mem.prune(2)
        m.eval()
        hist.append({"phase": pi + 1, "acc_after": [evaluate(m, PHASES[j], maps[j], device) for j in range(3)],
                     "active_neurons": int(m.mem.active.sum().item()),
                     "active_synapses": m.mem.active_synapses(),
                     "grow": m.mem.grow_events, "prune": m.mem.prune_events})
    final = [evaluate(m, PHASES[j], maps[j], device) for j in range(3)]
    return {"seed": seed, "use_mem": use_mem, "abc": final, "mean_ABC": round(sum(final) / 3, 4),
            "history": hist, "grow_events": m.mem.grow_events, "prune_events": m.mem.prune_events,
            "writes": m.mem.writes, "final_active_neurons": int(m.mem.active.sum().item()),
            "final_active_synapses": m.mem.active_synapses()}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-Razor2 core chain, base H=8: input tokens -> operator -> NSML dynamic memory read -> logits -> high-confidence writeback; 3-modality A/B/C; diagnostic; not full architecture proof",
           "pre_registration": "DLMPA-Razor2-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "conf_threshold": CONF, "Kmax": KMAX,
           "seeds": SEEDS, "runs": {"core": [], "no_mem": []}}
    for kind, use_mem in (("core", True), ("no_mem", False)):
        for s in SEEDS:
            r = run(s, use_mem, device); res["runs"][kind].append(r)
            print("DONE", kind, s, {k: r[k] for k in ("mean_ABC", "grow_events", "prune_events", "final_active_neurons", "writes")}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        c = res["runs"]["core"][i]; n = res["runs"]["no_mem"][i]
        ok = bool(c["mean_ABC"] >= .80 and c["grow_events"] > 0 and c["prune_events"] > 0
                  and c["mean_ABC"] >= n["mean_ABC"] + .10)
        rows.append({"seed": s, "core_mean_ABC": c["mean_ABC"], "no_mem_mean_ABC": n["mean_ABC"],
                     "grow": c["grow_events"], "prune": c["prune_events"], "writes": c["writes"],
                     "final_active_neurons": c["final_active_neurons"],
                     "final_active_synapses": c["final_active_synapses"], "passed_seed": ok})
    res["ceiling_still"] = bool(all(n["mean_ABC"] >= .95 for n in res["runs"]["no_mem"]))
    res["gate_rows"] = rows
    res["passed_prereg"] = bool((not res["ceiling_still"]) and all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
