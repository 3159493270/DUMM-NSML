# -*- coding: utf-8 -*-
"""DLMPA-AllMedia-200: feed all v12 media cards (image/music/video/text) through one Razor core chain for 200 epochs.
Task: card modality classification (4 classes); input is raw token field, no modality token.
NSML dynamic memory: grow/prune neurons, high-confidence writeback. 3 seeds; CPU.
Pre-registered: DLMPA-AllMedia-200-预注册-20261221.md. Mechanism/reaction test; not content understanding."""
import json, os, sys, time
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
D12 = os.path.join(ROOT, "教材", "扩展", "v12")
OUT = os.path.join(HERE, "razor_allmedia_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS, BATCH, LR = 200, 32, 1e-3
V, D, H, KMAX, NCLS = 512, 32, 64, 64, 4
PAD = 511; CONF = 0.90; MAXLEN = 128
WRITE_PER_EPOCH, PRUNE_PER_EPOCH, MIN_KEEP = 32, 2, 16


def load_cards():
    idx = {"image": 0, "music": 1, "video": 2, "text": 3}
    train, test = [], []
    for mod, label in idx.items():
        data = json.load(open(os.path.join(D12, f"{mod}_cards.json"), encoding="utf-8"))["cards"]
        for c in data:
            if mod == "text":
                raw = c["text"][:MAXLEN].encode("utf-8", errors="ignore")
                toks = [32 + (b % 160) for b in raw]  # 32..191
                toks = toks[:MAXLEN]
            else:
                toks = [min(max(int(t), 0), 7) for t in c["tokens"]]
            if not toks: continue
            (train if c.get("split") == "train" else test).append((mod, label, toks))
    return train, test


TRAIN, TEST = load_cards()


def collate(items):
    L = min(MAXLEN, max(len(t) for _, _, t in items))
    X = torch.full((len(items), L), PAD, dtype=torch.long)
    Y = torch.empty(len(items), dtype=torch.long)
    for i, (_, label, toks) in enumerate(items):
        seq = toks[:L]
        X[i, :len(seq)] = torch.tensor(seq); Y[i] = label
    return X, Y


class NSMLMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("keys", torch.zeros(KMAX, D))
        self.register_buffer("values", torch.zeros(KMAX, NCLS))
        self.register_buffer("active", torch.zeros(KMAX, dtype=torch.bool))
        self.register_buffer("usage", torch.zeros(KMAX))
        self.grow_events = 0; self.prune_events = 0; self.writes = 0; self.epoch_writes = 0
    def active_synapses(self): return int(self.active.sum().item()) * (D + NCLS)
    def read(self, x):
        if not self.active.any(): return torch.zeros(x.shape[0], NCLS, device=x.device), torch.zeros(x.shape[0], device=x.device)
        idx = self.active.nonzero(as_tuple=False).flatten()
        keys = self.keys[idx]; vals = self.values[idx]
        sim = (x @ keys.t()) / (D ** 0.5)
        att = torch.softmax(sim, dim=-1)
        self.usage[idx] += att.sum(0).detach()
        gate = torch.sigmoid(sim.max(dim=-1).values + 1.0)
        return att @ vals, gate
    def write(self, x, pred, conf):
        if self.epoch_writes >= WRITE_PER_EPOCH or x.shape[0] == 0: return 0
        pid = (~self.active).nonzero(as_tuple=False).flatten()
        if pid.numel() == 0: return 0
        i = int(conf.argmax().item()); slot = int(pid[0].item())
        with torch.no_grad():
            self.keys[slot] = x[i].detach(); self.values[slot] = 0
            self.values[slot, int(pred[i].item())] = 1.0
            self.active[slot] = True; self.usage[slot] = 0
        self.grow_events += 1; self.writes += 1; self.epoch_writes += 1
        return 1
    def prune(self, n=PRUNE_PER_EPOCH):
        idx = self.active.nonzero(as_tuple=False).flatten()
        if idx.numel() <= MIN_KEEP: return 0
        take = idx[torch.argsort(self.usage[idx])[:n]]
        with torch.no_grad():
            self.active[take] = False; self.keys[take] = 0; self.values[take] = 0; self.usage[take] = 0
        self.prune_events += int(take.numel())
        return int(take.numel())


class AllMediaRazor(nn.Module):
    def __init__(self, use_mem=True):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.base = nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, NCLS))
        self.mem = NSMLMemory(); self.use_mem = use_mem
    def forward(self, ids):
        mask = (ids != PAD).float()
        x = (self.emb(ids) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        logits = self.base(x)
        if self.use_mem:
            mem_logits, gate = self.mem.read(x)
            logits = logits + gate.unsqueeze(-1) * mem_logits
        return logits, x


@torch.no_grad()
def evaluate(m, data, device):
    m.eval(); X, Y = collate(data); X = X.to(device); Y = Y.to(device)
    logits, _ = m(X); loss = float(F.cross_entropy(logits, Y))
    acc = float((logits.argmax(-1) == Y).float().mean())
    return round(loss, 4), round(acc, 4)


def run(seed, device):
    torch.manual_seed(seed)
    m = AllMediaRazor().to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
    curve = []
    for epoch in range(1, EPOCHS + 1):
        m.train(); m.mem.epoch_writes = 0
        perm = torch.randperm(len(TRAIN), generator=torch.Generator().manual_seed(seed + epoch * 1000))
        tl, ta, n = 0.0, 0, 0
        for i in range(0, len(TRAIN), BATCH):
            items = [TRAIN[int(j)] for j in perm[i:i + BATCH]]
            X, Y = collate(items); X = X.to(device); Y = Y.to(device)
            logits, x = m(X); loss = F.cross_entropy(logits, Y)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss.detach().cpu()) * len(items); ta += int((logits.argmax(-1) == Y).sum()); n += len(items)
            # high-confidence self-writeback after update
            with torch.no_grad():
                logits2 = m(X)[0]; p = torch.softmax(logits2, -1); conf, pred = p.max(-1)
                hi = conf >= CONF
                if hi.any(): m.mem.write(x[hi], pred[hi], conf[hi])
        if epoch % 1 == 0 and m.use_mem: m.mem.prune(PRUNE_PER_EPOCH)
        dev_loss, dev_acc = evaluate(m, TEST, device)
        if epoch % 10 == 0 or epoch == 1:
            print(f"seed {seed} epoch {epoch} train_loss {tl/n:.4f} train_acc {ta/n:.4f} dev_loss {dev_loss} dev_acc {dev_acc} active {int(m.mem.active.sum())} grow {m.mem.grow_events} prune {m.mem.prune_events}", flush=True)
        if epoch % 10 == 0:
            curve.append({"epoch": epoch, "train_loss": round(tl/n, 4), "train_acc": round(ta/n, 4),
                          "dev_loss": dev_loss, "dev_acc": dev_acc, "active_neurons": int(m.mem.active.sum()),
                          "active_synapses": m.mem.active_synapses(), "grow": m.mem.grow_events,
                          "prune": m.mem.prune_events, "writes": m.mem.writes})
    dev_loss, dev_acc = evaluate(m, TEST, device)
    return {"seed": seed, "final_dev_loss": dev_loss, "final_dev_acc": dev_acc,
            "active_neurons": int(m.mem.active.sum()), "active_synapses": m.mem.active_synapses(),
            "grow_events": m.mem.grow_events, "prune_events": m.mem.prune_events, "writes": m.mem.writes,
            "curve": curve}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-AllMedia-200 all v12 media cards (image/music/video/text) modality classification; one Razor chain; 200 epochs; 3 seeds; not content understanding",
           "pre_registration": "DLMPA-AllMedia-200-预注册-20261221.md", "device": str(device),
           "epochs": EPOCHS, "batch": BATCH, "lr": LR, "train_n": len(TRAIN), "test_n": len(TEST),
           "train_by_modality": dict(Counter(x[0] for x in TRAIN)), "test_by_modality": dict(Counter(x[0] for x in TEST)),
           "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = run(s, device); res["runs"].append(r)
        print("DONE", s, {"final_dev_acc": r["final_dev_acc"], "grow": r["grow_events"], "prune": r["prune_events"]}, flush=True)
    res["passed_prereg"] = bool(all(r["final_dev_acc"] >= .80 and r["grow_events"] > 0 and r["prune_events"] > 0 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": [{k: r[k] for k in ("seed", "final_dev_acc", "final_dev_loss", "grow_events", "prune_events", "active_neurons")} for r in res["runs"]], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
