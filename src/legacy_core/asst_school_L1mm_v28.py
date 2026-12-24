# -*- coding: utf-8 -*-
"""L1MM v16：2 轮全量 probe + 第 3 轮只纠仍错项（v5 教材；lr 5e-4）；toy，非 AGI/大模型。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); EXT = os.path.join(ROOT, "教材", "扩展", "v10")
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT
import asst_school_L1mm_v6 as V6
import asst_school_L1mm_v9 as V9

OUT_R = os.path.join(HERE, "asst_school_L1mm_v28_results.json")
BASE_STEPS = 900; LR = 5e-4; CORRECT_ATTEMPTS = 2; CONSOLIDATE = 30; DROP = 0.15; WD = 1e-2
SEEDS = [20261221, 20261222, 20261223]


def load_all():
    def j(n): return json.load(open(os.path.join(EXT, n), encoding="utf-8"))["cards"]
    return j("music_cards.json"), j("image_cards.json"), j("video_cards.json"), j("text_cards.json")


def make_model():
    m = SchoolL1GPT(512)
    for layer in m.layers:
        layer.dropout1.p = DROP; layer.dropout2.p = DROP; layer.self_attn.dropout = DROP
    return m


def aug_card(c, rng):
    """非文本 probe 的 token 扰动变体（10% 位点替换为同类值域内随机值）；target title 不变。"""
    d = dict(c)
    toks = list(c.get("tokens", []))
    toks = list(toks)  # copy
    if toks:
        hi = 4 if c.get("modality") == "image" else 8
        k = max(1, int(len(toks) * 0.10))
        idx = rng.sample(range(len(toks)), min(k, len(toks)))
        for i in idx:
            toks[i] = rng.randrange(hi)
    d["tokens"] = toks
    d["id"] = str(c.get("id", "")) + "-aug-" + str(rng.randint(0, 10**9))
    return d


def targeted_round(m, opt, fails, corr, train_by, rng, device):
    """只对第2轮后仍错的 probe 再教一次；不改已对的项。"""
    log = []
    for c in fails:
        got, ok = V9.ask_card(m, V9.vocab, V9.inv, c, device)
        rec = {"id": c["id"], "modality": c["modality"], "want": c["title"], "first_got": got,
               "first_ok": bool(ok), "corrections": 0, "final_ok": bool(ok), "final_got": got}
        if not ok:
            corr = [x for x in corr if x["id"] != c["id"]] + [c]
            for att in range(1, CORRECT_ATTEMPTS + 1):
                batch = [rng.choice(train_by[k]) for k in ("text", "music", "image", "video")] + [rng.choice(corr) for _ in range(4)]
                V9.train_batch(m, opt, batch, device)
                got1, ok1 = V9.ask_card(m, V9.vocab, V9.inv, c, device)
                rec["corrections"] = att; rec["final_got"] = got1; rec["final_ok"] = bool(ok1)
                if ok1: break
        log.append(rec)
    if fails:
        pool = [x for v in train_by.values() for x in v] + corr * 2
        cl = V9.train_mix(m, opt, pool, CONSOLIDATE, rng, device)
    else:
        cl = None
    return log, corr, cl


def main():
    music, image, video, text = load_all()
    vocab, extras = V6.build_vocab(music, image, video, text); inv = {v: k for k, v in vocab.items()}
    V9.vocab = vocab; V9.inv = inv; V9.V = 512
    probes = json.load(open(os.path.join(EXT, "probe_cards.json"), encoding="utf-8"))["cards"]
    fresh = json.load(open(os.path.join(EXT, "probe_cards_v2.json"), encoding="utf-8"))["cards"]
    all_cards = {"music": music, "image": image, "video": video, "text": text}
    train_by = {k: [c for c in v if c["split"] == "train"] for k, v in all_cards.items()}
    dev_by = {k: [c for c in v if c["split"] == "dev"] for k, v in all_cards.items()}
    print("probes", len(probes), "counts", {k: len(v) for k, v in train_by.items()}, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = make_model(); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1MM v28 v10 + dropout .15 + AdamW wd .01 + dynamic correction + 20 steps augmented-probe teaching + fresh probe_v2 test; same-source caveat; toy; NOT AGI/LLM",
           "pre_registration": "L1MM-动态纠错-v28-probeaug-pre-registration-20261221.md", "device": str(device), "params": params,
           "base_steps": BASE_STEPS, "probe_n": len(probes), "fresh_probe_n": len(fresh), "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = make_model().to(device); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); t0 = time.time()
        bl = V9.train_base(m, opt, train_by, BASE_STEPS, rng, device)
        corr = []; logs = []
        for r in range(2):
            log, corr, cl = V9.teach_round(m, opt, probes, corr, train_by, rng, device)
            logs.append({"round": r + 1, "first_ok": round(sum(x["first_ok"] for x in log) / len(log), 4),
                         "final_ok": round(sum(x["final_ok"] for x in log) / len(log), 4),
                         "corrections": sum(x["corrections"] for x in log)})
            print("seed", seed, "full_round", r + 1, logs[-1], flush=True)
        # 找第2轮后仍错的 probe
        fails = []
        for c in probes:
            got, ok = V9.ask_card(m, V9.vocab, V9.inv, c, device)
            if not ok: fails.append(c)
        print("seed", seed, "fails_after_2rounds", len(fails), [c["id"] for c in fails], flush=True)
        tlog, corr, cl = targeted_round(m, opt, fails, corr, train_by, rng, device)
        print("seed", seed, "targeted_corrections", sum(x["corrections"] for x in tlog), "targeted_final_ok", sum(x["final_ok"] for x in tlog), "/", len(tlog), flush=True)
        # v28 追加：36 张教学 probe 各做 2 个 token 扰动变体，混合训练 20 步
        aug_probes = []
        for c in probes:
            for _ in range(2): aug_probes.append(aug_card(c, rng))
        aug_losses = []
        for _ in range(20):
            batch = [rng.choice(aug_probes) for _ in range(4)] + [rng.choice(train_by[k]) for k in ("text", "music", "image", "video")]
            aug_losses.append(V9.train_batch(m, opt, batch, device))
        aug_loss_mean = round(sum(aug_losses) / len(aug_losses), 4)
        print("seed", seed, "probe_aug_steps", 20, "aug_loss", aug_loss_mean, flush=True)
        probe_rows = []
        for c in probes:
            got, ok = V9.ask_card(m, V9.vocab, V9.inv, c, device)
            probe_rows.append({"id": c["id"], "modality": c["modality"], "ok": bool(ok)})
        probe_final = round(sum(r["ok"] for r in probe_rows) / len(probe_rows), 4)
        dv = V6.label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in dev_by[k]], device)
        dv_mean = round((dv["music"]["exact"] + dv["image"]["exact"] + dv["video"]["exact"]) / 3, 4)
        text_dev = V6.label_loss(m, vocab, dev_by["text"], device)
        fresh_rows = []
        for c in fresh:
            got, ok = V9.ask_card(m, V9.vocab, V9.inv, c, device)
            fresh_rows.append({"id": c["id"], "modality": c["modality"], "ok": bool(ok)})
        fresh_acc = round(sum(r["ok"] for r in fresh_rows) / len(fresh_rows), 4)
        passed = bool(probe_final >= 0.80 and dv_mean >= 0.20 and text_dev <= 3.145 and fresh_acc >= 0.70)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "base_loss": bl, "full_rounds": logs,
               "fails_after_2rounds": len(fails), "fails_ids": [c["id"] for c in fails],
               "targeted_log": tlog, "targeted_corrections": sum(x["corrections"] for x in tlog),
               "probe_aug_steps": 20, "probe_aug_loss": aug_loss_mean,
               "probe_final": probe_final, "probe_rows": probe_rows,
               "fresh_probe_final": fresh_acc, "fresh_probe_rows": fresh_rows,
               "dev_label": dv, "dev_label_exact_mean": dv_mean, "text_dev_ce": text_dev, "passed_seed": passed}
        res["runs"].append(run)
        print("SEED_DONE", seed, {"fails_after_2": len(fails), "probe_final": probe_final,
              "fresh_probe_final": fresh_acc, "dev_mod": {k: dv[k]["exact"] for k in ("music", "image", "video")},
              "dev_label_exact_mean": dv_mean, "text_dev_ce": text_dev, "passed_seed": passed,
              "elapsed_s": run["elapsed_s"]}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_probe_final"] = round(sum(r["probe_final"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_dev_label_exact"] = round(sum(r["dev_label_exact_mean"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_text_dev_ce"] = round(sum(r["text_dev_ce"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_fresh_probe_final"] = round(sum(r["fresh_probe_final"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_probe_final", "mean_fresh_probe_final", "mean_dev_label_exact", "mean_text_dev_ce", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
