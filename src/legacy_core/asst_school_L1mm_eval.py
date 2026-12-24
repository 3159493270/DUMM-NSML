# -*- coding: utf-8 -*-
"""L1MM v2：四模态教材 3-seed 喂食 + 标签读出/长文本 CE 验证（toy，非 AGI/大模型）。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import asst_school_L1mm as MM

OUT_R = os.path.join(HERE, "asst_school_L1mm_eval_results.json")
STEPS = 600; LR = 5e-4; BATCH_PER_MOD = 2
SEEDS = [20261221, 20261222, 20261223]
TAGS = {"music": MM.MUS, "image": MM.IMG, "video": MM.VID}


def greedy_label(m, vocab, inv, card, device, max_new=60):
    m.eval()
    tag = TAGS[card["modality"]]
    ids = [1, tag] + [MM.VALS[int(v) % 4] for v in card["tokens"]] + [3]
    pref = len(ids)
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            nxt = int(m(x)[0, -1].argmax().item())
            if nxt == 2: break
            ids.append(nxt)
    return "".join(inv.get(i, "") for i in ids[pref:])


def label_eval(m, vocab, inv, cards, device):
    rows = []
    for c in cards:
        want = "".join(ch for ch in str(c.get("title", c["id"])) if ch in vocab) or c["id"]
        got = greedy_label(m, vocab, inv, c, device)
        rows.append({"id": c["id"], "modality": c["modality"], "want": want, "got": got, "exact": got.strip() == want.strip()})
    out = {}
    for mod in ("music", "image", "video"):
        rs = [r for r in rows if r["modality"] == mod]
        out[mod] = {"n": len(rs), "exact": round(sum(r["exact"] for r in rs) / max(1, len(rs)), 4), "rows": rs}
    return out


def main():
    music, image, video, text = MM.load_all()
    vocab, extras = MM.build_vocab(music, image, video, text); inv = {v: k for k, v in vocab.items()}
    all_cards = {"music": music, "image": image, "video": video, "text": text}
    train_by = {k: [c for c in v if c.get("split", "train") == "train"] for k, v in all_cards.items()}
    dev_by = {k: [c for c in v if c.get("split") == "dev"] for k, v in all_cards.items()}
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = MM.SchoolL1GPT(512); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1MM v2 four-modality feed eval: 600 steps, 3 seeds; label exact is feed-readback (mostly memorization), not generalization; toy; NOT AGI/LLM",
           "pre_registration": "L1MM-喂食-v2-pre-registration-20261221.md", "device": str(device), "params": params,
           "counts_train": {k: len(v) for k, v in train_by.items()}, "counts_dev": {k: len(v) for k, v in dev_by.items()},
           "extras": len(extras), "steps": STEPS, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = MM.SchoolL1GPT(512).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time()
        losses = []
        for step in range(STEPS):
            batch = []
            for k in ("text", "music", "image", "video"):
                batch += [rng.choice(train_by[k]) for _ in range(BATCH_PER_MOD)]
            X, Y, M = MM.collate_mm(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
            logits = m(X); sel = M.reshape(-1) > 0
            loss = F.cross_entropy(logits.reshape(-1, 512)[sel], Y.reshape(-1)[sel])
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        tr = label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in train_by[k]], device)
        dv = label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in dev_by[k]], device)
        tr_mean = round((tr["music"]["exact"] + tr["image"]["exact"] + tr["video"]["exact"]) / 3, 4)
        text_train = MM.modality_losses(m, vocab, {"text": train_by["text"]}, device)["text"]
        text_dev = MM.modality_losses(m, vocab, {"text": dev_by["text"]}, device)["text"]
        passed = bool(tr_mean >= 0.80 and text_dev <= 3.5)
        all_pass = all_pass and passed
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss_mean": round(sum(losses) / len(losses), 4),
                            "train_label": tr, "dev_label": dv, "train_label_exact_mean": tr_mean,
                            "text_train_ce": text_train, "text_dev_ce": text_dev, "passed_seed": passed})
        print("SEED_DONE", seed, {"train_label_exact_mean": tr_mean, "train_mod_exact": {k: tr[k]["exact"] for k in ("music", "image", "video")},
              "dev_mod_exact": {k: dv[k]["exact"] for k in ("music", "image", "video")}, "text_train_ce": text_train, "text_dev_ce": text_dev,
              "passed_seed": passed, "elapsed_s": round(time.time() - t0, 1)}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_train_label_exact"] = round(sum(r["train_label_exact_mean"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_text_dev_ce"] = round(sum(r["text_dev_ce"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_train_label_exact", "mean_text_dev_ce", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
