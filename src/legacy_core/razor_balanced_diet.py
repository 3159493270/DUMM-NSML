# -*- coding: utf-8 -*-
"""DLMPA-BalancedDiet: same no-cap Razor mechanism; varied/balanced all-media feeding 200 rounds.
Diet: balanced 8 per modality + every 4th round single-modality; random crop (24..len) + 10% PAD dropout.
No mechanism change. 3 seeds; core vs no_mem; per-modality dev accuracy.
Pre-registered: DLMPA-BalancedDiet-预注册-20261221.md. Diet observation; not architecture proof."""
import json, os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import razor_allmedia_200 as A
import razor_online_nocap as R

OUT = os.path.join(HERE, "razor_balanced_diet_results.json")
SEEDS = [20261221, 20261222, 20261223]
ROUNDS, BATCH, LR = 200, 32, 1e-3
MODS = ["image", "music", "video", "text"]
BY_MOD = {m: [(lab, toks) for (mod, lab, toks) in A.TRAIN if mod == m] for m in MODS}
# label map from A.TRAIN: image 0/music 1/video 2/text 3; derive from data
LABEL = {}
for (mod, lab, toks) in A.TRAIN:
    LABEL[mod] = lab


def sample_item(mod, gen):
    lab, toks = BY_MOD[mod][int(torch.randint(0, len(BY_MOD[mod]), (1,), generator=gen))]
    L = len(toks)
    crop_len = int(torch.randint(24, max(24, L) + 1, (1,), generator=gen)) if L >= 24 else L
    crop_len = min(crop_len, L)
    start = int(torch.randint(0, L - crop_len + 1, (1,), generator=gen)) if L > crop_len else 0
    seq = list(toks[start:start + crop_len])
    # 10% token -> PAD (mean pooling ignores PAD)
    seq = [A.PAD if int(torch.randint(0, 10, (1,), generator=gen)) == 0 else t for t in seq]
    if all(t == A.PAD for t in seq):
        seq[0] = toks[start]
    return (mod, lab, seq)


def make_diet_batch(seed, rnd):
    gen = torch.Generator().manual_seed(seed + rnd * 1000 + 13)
    items = []
    if rnd % 4 == 0:  # single-modality round, rotate
        mod = MODS[((rnd // 4) - 1) % 4]
        items = [sample_item(mod, gen) for _ in range(BATCH)]
    else:  # balanced 8 per modality
        for mod in MODS:
            items += [sample_item(mod, gen) for _ in range(BATCH // 4)]
    return A.collate(items)


@torch.no_grad()
def evaluate(m, mem_on, device):
    m.eval(); X, Y = A.collate(A.TEST); X = X.to(device); Y = Y.to(device)
    logits, _ = m(X, mem_on=mem_on); loss = float(F.cross_entropy(logits, Y))
    acc = float((logits.argmax(-1) == Y).float().mean())
    per = {}
    for mod, lab in LABEL.items():
        idx = (Y == lab)
        if idx.any():
            per[mod] = round(float((logits[idx].argmax(-1) == Y[idx]).float().mean()), 4)
    return round(loss, 4), round(acc, 4), per


def run(seed, use_mem, device):
    torch.manual_seed(seed)
    m = R.RazorOnline(use_mem=use_mem).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    curve = []
    for rnd in range(1, ROUNDS + 1):
        m.train()
        X, Y = make_diet_batch(seed, rnd); X = X.to(device); Y = Y.to(device)
        logits, x = m(X, mem_on=True)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step()
        if m.use_mem:
            with torch.no_grad():
                logits2, _ = m(X, mem_on=True); p = torch.softmax(logits2, -1)
                conf, pred = p.max(-1); m.mem.write(x, pred, conf)
        if rnd % 20 == 0 or rnd == 1:
            fl, fa, fp = evaluate(m, True, device) if m.use_mem else evaluate(m, False, device)
            ol, oa, op = evaluate(m, False, device)
            curve.append({"round": rnd, "train_loss": round(float(loss.detach()), 4),
                          "full_dev_acc": fa, "memoff_dev_acc": oa, "full_per_mod": fp,
                          "memory_neurons": m.mem.active_neurons(), "memory_synapses": m.mem.active_synapses(),
                          "writes": m.mem.writes})
            print(f"seed {seed} rnd {rnd} full {fa} memoff {oa} mem {m.mem.active_neurons()} per {fp}", flush=True)
    fl, fa, fp = evaluate(m, True, device) if use_mem else evaluate(m, False, device)
    ol, oa, op = evaluate(m, False, device)
    ldiff = 0.0
    if use_mem:
        with torch.no_grad():
            X, Y = A.collate(A.TEST); X = X.to(device)
            lf, _ = m(X, mem_on=True); lo, _ = m(X, mem_on=False)
            ldiff = float((lf - lo).abs().max().detach().cpu())
    return {"seed": seed, "use_mem": use_mem, "final_full_acc": fa, "final_memoff_acc": oa,
            "final_full_per_mod": fp, "final_logits_diff": ldiff,
            "memory_neurons": m.mem.active_neurons(), "memory_synapses": m.mem.active_synapses(),
            "writes": m.mem.writes, "curve": curve}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-BalancedDiet: same no-cap mechanism; balanced modality + single-modality rotation + crop/PAD diet 200 rounds; 3 seeds; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-BalancedDiet-预注册-20261221.md", "device": str(device),
           "rounds": ROUNDS, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "diet": {"balanced_per_modality": 8, "single_modality_every_4th": True, "crop": "24..len", "pad_dropout": 0.1},
           "train_by_modality": {m: len(BY_MOD[m]) for m in MODS},
           "runs": {"core": [], "no_mem": []}}
    for kind, use_mem in (("core", True), ("no_mem", False)):
        for s in SEEDS:
            r = run(s, use_mem, device); res["runs"][kind].append(r)
            print("DONE", kind, s, {k: r[k] for k in ("final_full_acc", "final_memoff_acc", "final_full_per_mod", "memory_neurons")}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        c = res["runs"]["core"][i]; n = res["runs"]["no_mem"][i]
        used = (c["final_full_acc"] >= c["final_memoff_acc"] + .05) and (c["final_full_acc"] >= n["final_full_acc"] + .05)
        rows.append({"seed": s, "core_full_acc": c["final_full_acc"], "core_memoff_acc": c["final_memoff_acc"],
                     "no_mem_acc": n["final_full_acc"], "per_mod": c["final_full_per_mod"],
                     "memory_neurons": c["memory_neurons"], "writes": c["writes"],
                     "grew": c["memory_neurons"] > 0, "memory_used": used})
    res["gate_rows"] = rows
    res["all_learn_80"] = bool(all(r["core_full_acc"] >= .80 for r in rows))
    res["all_grew"] = bool(all(r["grew"] for r in rows))
    res["all_memory_used"] = bool(all(r["memory_used"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "all_learn_80": res["all_learn_80"],
                                "all_grew": res["all_grew"], "all_memory_used": res["all_memory_used"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
