# -*- coding: utf-8 -*-
"""DLMPA-Online-Long400: same no-cap/no-prune mechanism, online train+feed 400 rounds (continuation).
No mechanism change per user rule: only intervene if growth is mechanism-blocked.
Compare core vs no_mem and memory-on vs memory-off; logits diff diagnostic. 3 seeds; CPU.
Pre-registered: DLMPA-Online-Long400-预注册-20261221.md. Observation; not architecture proof."""
import json, os, sys, time
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import razor_allmedia_200 as A  # reuse TRAIN/TEST/collate only

OUT = os.path.join(HERE, "razor_online_long400_results.json")
SEEDS = [20261221, 20261222, 20261223]
ROUNDS, BATCH, LR = 400, 32, 1e-3
V, D, H, NCLS = 512, 32, 64, 4
CONF = 0.90


class DynamicNSML(nn.Module):
    """无上限动态记忆场：key 32 突触 + value 4 突触/神经元；高置信写回就长，不剪枝。"""
    def __init__(self):
        super().__init__()
        self.keys = torch.empty(0, D)
        self.values = torch.empty(0, NCLS)
        self.usage = torch.empty(0)
        self.grow_events = 0; self.writes = 0
    def active_neurons(self): return int(self.keys.shape[0])
    def active_synapses(self): return int(self.keys.shape[0]) * (D + NCLS)
    def read(self, x):
        n = self.keys.shape[0]
        if n == 0:
            return torch.zeros(x.shape[0], NCLS, device=x.device), torch.zeros(x.shape[0], device=x.device)
        sim = (x @ self.keys.t()) / (D ** 0.5)
        att = torch.softmax(sim, dim=-1)
        self.usage = self.usage + att.sum(0).detach()
        gate = torch.sigmoid(sim.max(dim=-1).values + 1.0)
        return att @ self.values, gate
    def write(self, x, pred, conf, threshold=CONF):
        hi = conf >= threshold
        if not bool(hi.any()): return 0
        xk = x[hi].detach()
        vv = F.one_hot(pred[hi].detach(), NCLS).float()
        self.keys = torch.cat([self.keys, xk], 0)
        self.values = torch.cat([self.values, vv], 0)
        self.usage = torch.cat([self.usage, torch.zeros(xk.shape[0])], 0)
        self.grow_events += int(xk.shape[0]); self.writes += int(xk.shape[0])
        return int(xk.shape[0])


class RazorOnline(nn.Module):
    def __init__(self, use_mem=True):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.base = nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, NCLS))
        self.mem = DynamicNSML(); self.use_mem = use_mem
    def forward(self, ids, mem_on=True):
        mask = (ids != A.PAD).float()
        x = (self.emb(ids) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        logits = self.base(x)
        if self.use_mem and mem_on:
            mem_logits, gate = self.mem.read(x)
            logits = logits + gate.unsqueeze(-1) * mem_logits
        return logits, x


@torch.no_grad()
def evaluate(m, mem_on, device):
    m.eval(); X, Y = A.collate(A.TEST); X = X.to(device); Y = Y.to(device)
    logits, _ = m(X, mem_on=mem_on); loss = float(F.cross_entropy(logits, Y))
    acc = float((logits.argmax(-1) == Y).float().mean())
    return round(loss, 4), round(acc, 4)


def run(seed, use_mem, device):
    torch.manual_seed(seed)
    m = RazorOnline(use_mem=use_mem).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
    curve = []
    for rnd in range(1, ROUNDS + 1):
        m.train()
        gen = torch.Generator().manual_seed(seed + rnd * 1000 + 7)
        idx = torch.randint(0, len(A.TRAIN), (BATCH,), generator=gen).tolist()
        X, Y = A.collate([A.TRAIN[i] for i in idx]); X = X.to(device); Y = Y.to(device)
        logits, x = m(X, mem_on=True)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step()
        if m.use_mem:
            with torch.no_grad():
                logits2, _ = m(X, mem_on=True); p = torch.softmax(logits2, -1)
                conf, pred = p.max(-1); m.mem.write(x, pred, conf)
        if rnd % 20 == 0 or rnd == 1:
            full_loss, full_acc = evaluate(m, True, device) if m.use_mem else evaluate(m, False, device)
            off_loss, off_acc = evaluate(m, False, device)
            curve.append({"round": rnd, "train_loss": round(float(loss.detach()), 4),
                          "full_dev_loss": full_loss, "full_dev_acc": full_acc,
                          "memoff_dev_loss": off_loss, "memoff_dev_acc": off_acc,
                          "memory_neurons": m.mem.active_neurons(), "memory_synapses": m.mem.active_synapses(),
                          "writes": m.mem.writes, "grow": m.mem.grow_events})
            print(f"seed {seed} rnd {rnd} train_loss {float(loss.detach()):.4f} full {full_acc} memoff {off_acc} mem {m.mem.active_neurons()}", flush=True)
    full_loss, full_acc = evaluate(m, True, device) if use_mem else evaluate(m, False, device)
    off_loss, off_acc = evaluate(m, False, device)
    ldiff = 0.0
    if use_mem:
        with torch.no_grad():
            X, Y = A.collate(A.TEST); X = X.to(device)
            lf, _ = m(X, mem_on=True); lo, _ = m(X, mem_on=False)
            ldiff = float((lf - lo).abs().max().detach().cpu())
    return {"seed": seed, "use_mem": use_mem, "final_full_loss": full_loss, "final_full_acc": full_acc,
            "final_memoff_loss": off_loss, "final_memoff_acc": off_acc,
            "final_logits_diff": ldiff,
            "memory_neurons": m.mem.active_neurons(), "memory_synapses": m.mem.active_synapses(),
            "writes": m.mem.writes, "grow_events": m.mem.grow_events, "curve": curve}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-Online-Long400: same no-cap/no-prune mechanism, no intervention; online train+feed 400 rounds; all v12 media cards; 4-class modality; 3 seeds; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-Online-Long400-预注册-20261221.md", "device": str(device),
           "rounds": ROUNDS, "batch": BATCH, "lr": LR, "conf": CONF,
           "train_n": len(A.TRAIN), "test_n": len(A.TEST), "runs": {"core": [], "no_mem": []}}
    for kind, use_mem in (("core", True), ("no_mem", False)):
        for s in SEEDS:
            r = run(s, use_mem, device); res["runs"][kind].append(r)
            print("DONE", kind, s, {k: r[k] for k in ("final_full_acc", "final_memoff_acc", "memory_neurons", "writes")}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        c = res["runs"]["core"][i]; n = res["runs"]["no_mem"][i]
        learn = c["final_full_acc"] >= .80
        grew = c["memory_neurons"] > 0
        used = (c["final_full_acc"] >= c["final_memoff_acc"] + .05) and (c["final_full_acc"] >= n["final_full_acc"] + .05)
        rows.append({"seed": s, "core_full_acc": c["final_full_acc"], "core_memoff_acc": c["final_memoff_acc"],
                     "no_mem_acc": n["final_full_acc"], "memory_neurons": c["memory_neurons"],
                     "memory_synapses": c["memory_synapses"], "writes": c["writes"],
                     "learn": learn, "grew": grew, "memory_used": used,
                     "passed_seed": bool(learn and grew and used)})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
