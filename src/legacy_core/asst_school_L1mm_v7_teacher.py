# -*- coding: utf-8 -*-
"""L1MM v7：多模态 probe 动态纠错（v4 教材 + probe_cards）；toy，非 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); EXT = os.path.join(ROOT, "教材", "扩展", "v4")
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT
import asst_school_L1mm_v6 as V6

OUT_R = os.path.join(HERE, "asst_school_L1mm_v7_results.json")
STEPS = 600; CORRECT_STEPS = 6; CORRECT_ATTEMPTS = 2; CONSOLIDATE = 30
SEEDS = [20261221, 20261222, 20261223]


def train_batch(m, opt, items, device):
    X, Y, M = V6.collate_mm(vocab, items); X = X.to(device); Y = Y.to(device); M = M.to(device)
    logits = m(X); sel = M.reshape(-1) > 0
    loss = F.cross_entropy(logits.reshape(-1, 512)[sel], Y.reshape(-1)[sel])
    opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach().cpu())


def train_mix(m, opt, items, steps, rng, device):
    m.train(); ls = []
    for _ in range(steps):
        batch = [rng.choice(items) for _ in range(8)]
        ls.append(train_batch(m, opt, batch, device))
    return round(sum(ls) / max(1, len(ls)), 4)


def train_base(m, opt, train_by, steps, rng, device):
    m.train(); ls = []
    for _ in range(steps):
        batch = []
        for k in ("text", "music", "image", "video"):
            batch += [rng.choice(train_by[k]) for _ in range(2)]
        ls.append(train_batch(m, opt, batch, device))
    return round(sum(ls) / max(1, len(ls)), 4)


def ask_card(m, vocab, inv, c, device):
    want = "".join(ch for ch in str(c.get("title", c["id"])) if ch in vocab) or c["id"]
    got = V6.greedy_label(m, vocab, inv, c, device)
    return got, got.strip() == want.strip()


def teach_round(m, opt, probes, corr, train_by, rng, device):
    log = []
    for c in probes:
        got, ok = ask_card(m, vocab, inv, c, device)
        rec = {"id": c["id"], "modality": c["modality"], "want": c["title"], "first_got": got,
               "first_ok": bool(ok), "corrections": 0, "final_ok": bool(ok), "final_got": got}
        if not ok:
            corr = [x for x in corr if x["id"] != c["id"]] + [c]
            for att in range(1, CORRECT_ATTEMPTS + 1):
                # 4 条 train（四模态各 1）+ 4 条纠错/回放混批
                batch = [rng.choice(train_by[k]) for k in ("text", "music", "image", "video")] + [rng.choice(corr) for _ in range(4)]
                train_batch(m, opt, batch, device)
                got1, ok1 = ask_card(m, vocab, inv, c, device)
                rec["corrections"] = att; rec["final_got"] = got1; rec["final_ok"] = bool(ok1)
                if ok1: break
        log.append(rec)
    # 巩固：train + corr 回放
    pool = [x for v in train_by.values() for x in v] + corr * 2
    cl = train_mix(m, opt, pool, CONSOLIDATE, rng, device)
    return log, corr, cl


def main():
    global vocab, inv, V
    music, image, video, text = V6.load_all()
    vocab, extras = V6.build_vocab(music, image, video, text); inv = {v: k for k, v in vocab.items()}; V = 512
    probes = json.load(open(os.path.join(EXT, "probe_cards.json"), encoding="utf-8"))["cards"]
    all_cards = {"music": music, "image": image, "video": video, "text": text}
    train_by = {k: [c for c in v if c["split"] == "train"] for k, v in all_cards.items()}
    dev_by = {k: [c for c in v if c["split"] == "dev"] for k, v in all_cards.items()}
    print("probes", len(probes), "counts train", {k: len(v) for k, v in train_by.items()}, "dev", {k: len(v) for k, v in dev_by.items()}, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(512); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1MM v7 multimodal probe correction (probe same-source; dev frozen same-source); toy; NOT AGI/LLM",
           "pre_registration": "L1MM-动态纠错-v7-pre-registration-20261221.md", "device": str(device), "params": params,
           "probe_n": len(probes), "base_steps": STEPS, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(512).to(device); opt = torch.optim.Adam(m.parameters(), lr=5e-4); t0 = time.time()
        bl = train_base(m, opt, train_by, STEPS, rng, device)
        corr = []
        log1, corr, c1 = teach_round(m, opt, probes, corr, train_by, rng, device)
        log2, corr, c2 = teach_round(m, opt, probes, corr, train_by, rng, device)
        # 最终 probe 评测
        probe_rows = []
        for c in probes:
            got, ok = ask_card(m, vocab, inv, c, device)
            probe_rows.append({"id": c["id"], "modality": c["modality"], "ok": bool(ok)})
        probe_final = round(sum(r["ok"] for r in probe_rows) / len(probe_rows), 4)
        dv = V6.label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in dev_by[k]], device)
        dv_mean = round((dv["music"]["exact"] + dv["image"]["exact"] + dv["video"]["exact"]) / 3, 4)
        text_dev = V6.label_loss(m, vocab, dev_by["text"], device)
        passed = bool(probe_final >= 0.80 and dv_mean >= 0.20 and text_dev <= 3.145)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "base_loss": bl,
               "probe_first_round1": round(sum(r["first_ok"] for r in log1) / len(log1), 4),
               "probe_after_correction_round1": round(sum(r["final_ok"] for r in log1) / len(log1), 4),
               "probe_after_teach_round2": round(sum(r["final_ok"] for r in log2) / len(log2), 4),
               "probe_final": probe_final, "probe_round2_log": log2,
               "dev_label": dv, "dev_label_exact_mean": dv_mean, "text_dev_ce": text_dev,
               "correction_buffer_ids": [x["id"] for x in corr], "passed_seed": passed}
        res["runs"].append(run)
        print("SEED_DONE", seed, {"base_loss": bl, "probe_first_round1": run["probe_first_round1"],
              "probe_after_correction_round1": run["probe_after_correction_round1"], "probe_final": probe_final,
              "dev_mod": {k: dv[k]["exact"] for k in ("music", "image", "video")}, "dev_label_exact_mean": dv_mean,
              "text_dev_ce": text_dev, "passed_seed": passed, "elapsed_s": run["elapsed_s"]}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_probe_first_round1"] = round(sum(r["probe_first_round1"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_probe_final"] = round(sum(r["probe_final"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_dev_label_exact"] = round(sum(r["dev_label_exact_mean"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_text_dev_ce"] = round(sum(r["text_dev_ce"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_probe_first_round1", "mean_probe_final",
          "mean_dev_label_exact", "mean_text_dev_ce", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
