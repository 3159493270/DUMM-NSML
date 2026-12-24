# -*- coding: utf-8 -*-
"""DLMPA-ThreeTrack: feed / nurture / practice three-track training with video-heavy diet.
Feed: base forward (mem off) + CE; Nurture: high-confidence writeback grows memory; Practice: mem-on forward CE.
No mechanism change (dynamic unbounded memory, no prune). 3 seeds; core vs no_practice; CPU.
Pre-registered: DLMPA-ThreeTrack-预注册-20261221.md. Training-program test; not architecture proof."""
import json, os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import razor_allmedia_200 as A
import razor_online_nocap as R

OUT = os.path.join(HERE, "razor_three_track_results.json")
SEEDS = [20261221, 20261222, 20261223]
ROUNDS, BATCH, LR = 200, 32, 1e-3
MODS = ["image", "music", "video", "text"]
BY_MOD = {m: [(lab, toks) for (mod, lab, toks) in A.TRAIN if mod == m] for m in MODS}
LABEL = {}
for (mod, lab, toks) in A.TRAIN:
    LABEL[mod] = lab


def sample_item(mod, gen):
    lab, toks = BY_MOD[mod][int(torch.randint(0, len(BY_MOD[mod]), (1,), generator=gen))]
    L = len(toks)
    if mod == "video":
        seq = list(toks)  # video: keep full 64, no crop/no dropout (补营养)
    else:
        crop_len = int(torch.randint(24, max(24, L) + 1, (1,), generator=gen)) if L >= 24 else L
        crop_len = min(crop_len, L)
        start = int(torch.randint(0, L - crop_len + 1, (1,), generator=gen)) if L > crop_len else 0
        seq = list(toks[start:start + crop_len])
        seq = [A.PAD if int(torch.randint(0, 10, (1,), generator=gen)) == 0 else t for t in seq]
        if all(t == A.PAD for t in seq):
            seq[0] = toks[start]
    return (mod, lab, seq)


def make_diet_batch(seed, rnd, salt=0):
    gen = torch.Generator().manual_seed(seed + rnd * 1000 + salt + 13)
    items = []
    if rnd % 4 == 0:  # single-modality rotate
        mod = MODS[((rnd // 4) - 1) % 4]
        items = [sample_item(mod, gen) for _ in range(BATCH)]
    elif rnd % 4 == 2:  # video-heavy
        counts = {"video": 16, "image": 8, "music": 4, "text": 4}
        for mod in MODS:
            items += [sample_item(mod, gen) for _ in range(counts[mod])]
    else:  # balanced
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


def run(seed, practice, device):
    torch.manual_seed(seed)
    m = R.RazorOnline(use_mem=True).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    curve = []
    for rnd in range(1, ROUNDS + 1):
        m.train()
        # 喂：base forward (memory read off)
        X, Y = make_diet_batch(seed, rnd, 0); X = X.to(device); Y = Y.to(device)
        logits, x = m(X, mem_on=False); loss_feed = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss_feed.backward(); opt.step()
        # 养：高置信写回（base 置信），动态生长
        with torch.no_grad():
            logits2, _ = m(X, mem_on=False); p = torch.softmax(logits2, -1)
            conf, pred = p.max(-1); m.mem.write(x, pred, conf)
        # 练：带记忆读出的练习，同食谱再采一个 batch
        loss_prac = 0.0
        if practice:
            Xp, Yp = make_diet_batch(seed, rnd, 50000); Xp = Xp.to(device); Yp = Yp.to(device)
            logits_p, _ = m(Xp, mem_on=True); loss_prac = F.cross_entropy(logits_p, Yp)
            opt.zero_grad(); loss_prac.backward(); opt.step()
        if rnd % 20 == 0 or rnd == 1:
            fl, fa, fp = evaluate(m, True, device); ol, oa, op = evaluate(m, False, device)
            curve.append({"round": rnd, "feed_loss": round(float(loss_feed.detach()), 4),
                          "practice_loss": round(float(loss_prac.detach()), 4) if practice else None,
                          "full_dev_acc": fa, "memoff_dev_acc": oa, "full_per_mod": fp,
                          "memory_neurons": m.mem.active_neurons(), "memory_synapses": m.mem.active_synapses(),
                          "writes": m.mem.writes})
            print(f"seed {seed} prac {practice} rnd {rnd} full {fa} memoff {oa} mem {m.mem.active_neurons()} per {fp}", flush=True)
    fl, fa, fp = evaluate(m, True, device); ol, oa, op = evaluate(m, False, device)
    ldiff = 0.0
    with torch.no_grad():
        X, Y = A.collate(A.TEST); X = X.to(device)
        lf, _ = m(X, mem_on=True); lo, _ = m(X, mem_on=False)
        ldiff = float((lf - lo).abs().max().detach().cpu())
    return {"seed": seed, "practice": practice, "final_full_acc": fa, "final_memoff_acc": oa,
            "final_full_per_mod": fp, "final_full_loss": fl, "final_logits_diff": ldiff,
            "memory_neurons": m.mem.active_neurons(), "memory_synapses": m.mem.active_synapses(),
            "writes": m.mem.writes, "curve": curve}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-ThreeTrack: feed/nurture/practice; video-heavy varied diet; no mechanism change; 3 seeds; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-ThreeTrack-预注册-20261221.md", "device": str(device),
           "rounds": ROUNDS, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "diet": {"single_every_4": True, "video_heavy_every_4": "16 video/8 image/4 music/4 text",
                    "balanced": "8 each", "video_full": True, "crop_others": "24..len + 10% PAD"},
           "train_by_modality": {m: len(BY_MOD[m]) for m in MODS},
           "runs": {"core": [], "no_practice": []}}
    for kind, practice in (("core", True), ("no_practice", False)):
        for s in SEEDS:
            r = run(s, practice, device); res["runs"][kind].append(r)
            print("DONE", kind, s, {k: r[k] for k in ("final_full_acc", "final_memoff_acc", "final_full_per_mod", "memory_neurons")}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        c = res["runs"]["core"][i]; n = res["runs"]["no_practice"][i]
        used = (c["final_full_acc"] >= c["final_memoff_acc"] + .05) and (c["final_full_acc"] >= n["final_full_acc"] + .05)
        rows.append({"seed": s, "core_full_acc": c["final_full_acc"], "core_memoff_acc": c["final_memoff_acc"],
                     "core_per_mod": c["final_full_per_mod"], "no_practice_full_acc": n["final_full_acc"],
                     "no_practice_per_mod": n["final_full_per_mod"],
                     "memory_neurons": c["memory_neurons"], "writes": c["writes"],
                     "grew": c["memory_neurons"] > 0, "memory_used": used,
                     "all_mod_ge_60": bool(all(v >= .60 for v in c["final_full_per_mod"].values()))})
    res["gate_rows"] = rows
    res["all_learn_80"] = bool(all(r["core_full_acc"] >= .80 for r in rows))
    res["all_grew"] = bool(all(r["grew"] for r in rows))
    res["all_video_ge_60"] = bool(all(r["core_per_mod"].get("video", 0) >= .60 for r in rows))
    res["all_memory_used"] = bool(all(r["memory_used"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "all_learn_80": res["all_learn_80"],
                                "all_grew": res["all_grew"], "all_video_ge_60": res["all_video_ge_60"],
                                "all_memory_used": res["all_memory_used"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
