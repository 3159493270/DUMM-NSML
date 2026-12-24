# -*- coding: utf-8 -*-
"""DLMPA-Stress: bigger data/dim/batch/rounds/practice, same no-cap Razor memory mechanism.
Feed (base, mem-off) + Nurture (high-confidence writeback) + Practice (2 steps, mem-on).
Adds raw materials_v12 images/audio tokens; D=64, H=128, batch48, 300 rounds; 3 seeds; CPU.
Pre-registered: DLMPA-Stress-预注册-20261221.md. Stress test; not architecture proof."""
import json, os, sys
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import razor_allmedia_200 as A
import dlmpa_r10_context as R10

OUT = os.path.join(HERE, "razor_stress_results.json")
SEEDS = [20261221, 20261222, 20261223]
ROUNDS, BATCH, LR = 300, 48, 1e-3
V, D, H, NCLS = 512, 64, 128, 4
CONF = 0.90
PAD = A.PAD
MODS = ["image", "music", "video", "text"]
RAW_OFF = 256

# ---- build extended data: v12 cards + raw materials_v12 image/audio tokens ----
TRAIN = list(A.TRAIN); TEST = list(A.TEST)
raw_train = 0; raw_test = 0
for split, dest in (("train", TRAIN), ("test", TEST)):
    src = R10.TRAIN if split == "train" else R10.TEST
    for cls, items in src.items():
        for mod, toks in items:
            if mod == 300:
                m, lab = "image", 0
            elif mod == 301:
                m, lab = "music", 1
            else:
                continue
            off = [RAW_OFF + int(t) for t in toks]
            dest.append((m, lab, off))
            if split == "train": raw_train += 1
            else: raw_test += 1
# rebuild per-mod lists
BY_MOD = {m: [(lab, toks) for (mod, lab, toks) in TRAIN if mod == m] for m in MODS}
LABEL = {}
for (mod, lab, toks) in TRAIN: LABEL[mod] = lab


def sample_item(mod, gen):
    lab, toks = BY_MOD[mod][int(torch.randint(0, len(BY_MOD[mod]), (1,), generator=gen))]
    L = len(toks)
    if mod == "video":
        seq = list(toks)
    else:
        crop_len = int(torch.randint(24, max(24, L) + 1, (1,), generator=gen)) if L >= 24 else L
        crop_len = min(crop_len, L)
        start = int(torch.randint(0, L - crop_len + 1, (1,), generator=gen)) if L > crop_len else 0
        seq = list(toks[start:start + crop_len])
        seq = [PAD if int(torch.randint(0, 10, (1,), generator=gen)) == 0 else t for t in seq]
        if all(t == PAD for t in seq): seq[0] = toks[start]
    return (mod, lab, seq)


def collate(items):
    L = min(A.MAXLEN, max(len(t) for _, _, t in items))
    X = torch.full((len(items), L), PAD, dtype=torch.long)
    Y = torch.empty(len(items), dtype=torch.long)
    for i, (_, lab, toks) in enumerate(items):
        seq = toks[:L]; X[i, :len(seq)] = torch.tensor(seq); Y[i] = lab
    return X, Y


def make_diet_batch(seed, rnd, salt=0):
    gen = torch.Generator().manual_seed(seed + rnd * 1000 + salt + 13)
    items = []
    if rnd % 4 == 0:
        mod = MODS[((rnd // 4) - 1) % 4]
        items = [sample_item(mod, gen) for _ in range(BATCH)]
    elif rnd % 4 == 2:
        # video-heavy: 50% video, 25% image, rest music/text
        counts = {"video": BATCH // 2, "image": BATCH // 4, "music": BATCH // 8, "text": BATCH - BATCH // 2 - BATCH // 4 - BATCH // 8}
        for mod in MODS:
            items += [sample_item(mod, gen) for _ in range(counts[mod])]
    else:
        for mod in MODS:
            items += [sample_item(mod, gen) for _ in range(BATCH // 4)]
    return collate(items)


class DynMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = torch.empty(0, D); self.values = torch.empty(0, NCLS); self.usage = torch.empty(0)
        self.writes = 0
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
    def write(self, x, pred, conf):
        hi = conf >= CONF
        if not bool(hi.any()): return 0
        xk = x[hi].detach(); vv = F.one_hot(pred[hi].detach(), NCLS).float()
        self.keys = torch.cat([self.keys, xk], 0); self.values = torch.cat([self.values, vv], 0)
        self.usage = torch.cat([self.usage, torch.zeros(xk.shape[0])], 0)
        self.writes += int(xk.shape[0]); return int(xk.shape[0])


class StressModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.base = nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, NCLS))
        self.mem = DynMemory()
    def forward(self, ids, mem_on=True):
        mask = (ids != PAD).float()
        x = (self.emb(ids) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        logits = self.base(x)
        if mem_on:
            ml, gate = self.mem.read(x); logits = logits + gate.unsqueeze(-1) * ml
        return logits, x


@torch.no_grad()
def evaluate(m, mem_on, device):
    m.eval(); X, Y = collate(TEST); X = X.to(device); Y = Y.to(device)
    logits, _ = m(X, mem_on=mem_on); loss = float(F.cross_entropy(logits, Y))
    acc = float((logits.argmax(-1) == Y).float().mean())
    per = {}
    for mod, lab in LABEL.items():
        idx = (Y == lab)
        if idx.any(): per[mod] = round(float((logits[idx].argmax(-1) == Y[idx]).float().mean()), 4)
    return round(loss, 4), round(acc, 4), per


def run(seed, device):
    torch.manual_seed(seed)
    m = StressModel().to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
    curve = []
    for rnd in range(1, ROUNDS + 1):
        m.train()
        X, Y = make_diet_batch(seed, rnd, 0); X = X.to(device); Y = Y.to(device)
        logits, x = m(X, mem_on=False); loss_feed = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss_feed.backward(); opt.step()
        with torch.no_grad():
            l2, _ = m(X, mem_on=False); p = torch.softmax(l2, -1); conf, pred = p.max(-1)
            m.mem.write(x, pred, conf)
        practice_losses = []
        for k in range(2):
            Xp, Yp = make_diet_batch(seed, rnd, 50000 + k * 10000); Xp = Xp.to(device); Yp = Yp.to(device)
            lp, _ = m(Xp, mem_on=True); loss_p = F.cross_entropy(lp, Yp)
            opt.zero_grad(); loss_p.backward(); opt.step(); practice_losses.append(round(float(loss_p.detach()), 4))
        if rnd % 25 == 0 or rnd == 1:
            fl, fa, fp = evaluate(m, True, device); ol, oa, op = evaluate(m, False, device)
            curve.append({"round": rnd, "feed_loss": round(float(loss_feed.detach()), 4),
                          "practice_losses": practice_losses, "full_dev_acc": fa, "memoff_dev_acc": oa,
                          "full_per_mod": fp, "memory_neurons": m.mem.active_neurons(),
                          "memory_synapses": m.mem.active_synapses(), "writes": m.mem.writes})
            print(f"seed {seed} rnd {rnd} full {fa} memoff {oa} mem {m.mem.active_neurons()} per {fp}", flush=True)
    fl, fa, fp = evaluate(m, True, device); ol, oa, op = evaluate(m, False, device)
    ldiff = 0.0
    with torch.no_grad():
        X, Y = collate(TEST); X = X.to(device)
        lf, _ = m(X, mem_on=True); lo, _ = m(X, mem_on=False)
        ldiff = float((lf - lo).abs().max().detach().cpu())
    return {"seed": seed, "final_full_acc": fa, "final_memoff_acc": oa, "final_full_per_mod": fp,
            "final_full_loss": fl, "final_logits_diff": ldiff,
            "memory_neurons": m.mem.active_neurons(), "memory_synapses": m.mem.active_synapses(),
            "writes": m.mem.writes, "curve": curve}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-Stress: bigger data/dim/batch/rounds/practice; same no-cap Razor mechanism; 3 seeds; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-Stress-预注册-20261221.md", "device": str(device),
           "rounds": ROUNDS, "batch": BATCH, "lr": LR, "D": D, "H": H, "practice_steps": 2,
           "train_n": len(TRAIN), "dev_n": len(TEST), "raw_train_added": raw_train, "raw_dev_added": raw_test,
           "train_by_modality": dict(Counter(x[0] for x in TRAIN)), "dev_by_modality": dict(Counter(x[0] for x in TEST)),
           "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = run(s, device); res["runs"].append(r)
        print("DONE", s, {k: r[k] for k in ("final_full_acc", "final_memoff_acc", "final_full_per_mod", "memory_neurons")}, flush=True)
    rows = []
    for r in res["runs"]:
        rows.append({"seed": r["seed"], "full_acc": r["final_full_acc"], "memoff_acc": r["final_memoff_acc"],
                     "per_mod": r["final_full_per_mod"], "memory_neurons": r["memory_neurons"],
                     "writes": r["writes"], "grew": r["memory_neurons"] > 0,
                     "memory_used": r["final_full_acc"] >= r["final_memoff_acc"] + .05,
                     "video_ge_60": r["final_full_per_mod"].get("video", 0) >= .60})
    res["gate_rows"] = rows
    res["all_learn_80"] = bool(all(r["full_acc"] >= .80 for r in rows))
    res["all_grew"] = bool(all(r["grew"] for r in rows))
    res["all_memory_used"] = bool(all(r["memory_used"] for r in rows))
    res["all_video_ge_60"] = bool(all(r["video_ge_60"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"rows": rows, "all_learn_80": res["all_learn_80"], "all_grew": res["all_grew"],
                                "all_memory_used": res["all_memory_used"], "all_video_ge_60": res["all_video_ge_60"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
