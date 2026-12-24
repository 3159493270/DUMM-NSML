# -*- coding: utf-8 -*-
"""L1MM v5：v3 教材 1100 步喂食验证（判据同 v4；toy，非 AGI/大模型）。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); EXT = os.path.join(ROOT, "教材", "扩展", "v3")
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT
from asst_school_L1mm import VALS, IMG, MUS, VID
import asst_school_L1mm_v4 as V4

OUT_R = os.path.join(HERE, "asst_school_L1mm_v5_results.json")
STEPS = 1100
SEEDS = [20261221, 20261222, 20261223]
TAGS = V4.TAGS


def main():
    music, image, video, text = V4.load_all()
    vocab, extras = V4.build_vocab(music, image, video, text); inv = {v: k for k, v in vocab.items()}
    all_cards = {"music": music, "image": image, "video": video, "text": text}
    train_by = {k: [c for c in v if c["split"] == "train"] for k, v in all_cards.items()}
    dev_by = {k: [c for c in v if c["split"] == "dev"] for k, v in all_cards.items()}
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(512); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1MM v5 v3 pack 1100 steps; same-source dev caveat; toy; NOT AGI/LLM",
           "pre_registration": "L1MM-喂食-v5-pre-registration-20261221.md", "device": str(device), "params": params,
           "steps": STEPS, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(512).to(device); opt = torch.optim.Adam(m.parameters(), lr=5e-4); t0 = time.time(); losses = []
        for step in range(STEPS):
            batch = []
            for k in ("text", "music", "image", "video"):
                batch += [rng.choice(train_by[k]) for _ in range(2)]
            X, Y, M = V4.collate_mm(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
            logits = m(X); sel = M.reshape(-1) > 0
            loss = F.cross_entropy(logits.reshape(-1, 512)[sel], Y.reshape(-1)[sel])
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        tr = V4.label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in train_by[k]], device)
        dv = V4.label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in dev_by[k]], device)
        tr_mean = round((tr["music"]["exact"] + tr["image"]["exact"] + tr["video"]["exact"]) / 3, 4)
        dv_mean = round((dv["music"]["exact"] + dv["image"]["exact"] + dv["video"]["exact"]) / 3, 4)
        text_train = V4.label_loss(m, vocab, train_by["text"], device); text_dev = V4.label_loss(m, vocab, dev_by["text"], device)
        passed = bool(tr_mean >= 0.80 and dv_mean >= 0.20 and text_dev <= 3.145)
        all_pass = all_pass and passed
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss_mean": round(sum(losses) / len(losses), 4),
                            "train_label": tr, "dev_label": dv, "train_label_exact_mean": tr_mean, "dev_label_exact_mean": dv_mean,
                            "text_train_ce": text_train, "text_dev_ce": text_dev, "passed_seed": passed})
        print("SEED_DONE", seed, {"train_label_exact_mean": tr_mean, "train_mod": {k: tr[k]["exact"] for k in ("music", "image", "video")},
              "dev_mod": {k: dv[k]["exact"] for k in ("music", "image", "video")}, "dev_label_exact_mean": dv_mean,
              "text_train_ce": text_train, "text_dev_ce": text_dev, "passed_seed": passed, "elapsed_s": round(time.time() - t0, 1)}, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_train_label_exact"] = round(sum(r["train_label_exact_mean"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_dev_label_exact"] = round(sum(r["dev_label_exact_mean"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_text_dev_ce"] = round(sum(r["text_dev_ce"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "mean_train_label_exact", "mean_dev_label_exact", "mean_text_dev_ce", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
