# -*- coding: utf-8 -*-
"""L1MM v3：扩展教材 v2（音乐36/图片15/视频8/长文本300）3-seed 喂食验证（toy；非 AGI/大模型）。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); EXT = os.path.join(ROOT, "教材", "扩展", "v2")
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, collate
from asst_school_L1mm import VALS, TXT, IMG, MUS, VID

OUT_R = os.path.join(HERE, "asst_school_L1mm_v3_results.json")
STEPS = 800; LR = 5e-4; BATCH_PER_MOD = 2
SEEDS = [20261221, 20261222, 20261223]
TAGS = {"music": MUS, "image": IMG, "video": VID}


def load_all():
    def j(n): return json.load(open(os.path.join(EXT, n), encoding="utf-8"))["cards"]
    return j("music_cards.json"), j("image_cards.json"), j("video_cards.json"), j("text_cards.json")


def build_vocab(music, image, video, text):
    l0 = json.load(open(os.path.join(HERE, "asst_school_L0_all_vocab.json"), encoding="utf-8"))["vocab"]
    vocab = dict(l0); extras = set()
    for cards in (music, image, video):
        for c in cards:
            extras |= {ch for ch in str(c.get("title", "")) if ch not in vocab}
    for c in text:
        extras |= {ch for ch in c["text"] if ch not in vocab}
    nxt = 326
    for ch in sorted(extras):
        if nxt >= 384: break
        vocab[ch] = nxt; nxt += 1
    return vocab, sorted(extras)


def card_seq(vocab, c):
    tag = TAGS[c["modality"]]
    seq = [1, tag] + [VALS[int(v) % 4] for v in c["tokens"]] + [3]
    title = "".join(ch for ch in str(c.get("title", c["id"])) if ch in vocab) or c["id"]
    seq += [vocab[ch] for ch in title if ch in vocab] + [2]
    plen = 2 + len(c["tokens"]) + 1
    return seq, plen


def text_seq(vocab, c):
    ids = [vocab.get(ch, 0) for ch in c["text"]]
    return [1] + ids, 1


def make_item(vocab, c):
    seq, plen = text_seq(vocab, c) if c["modality"] == "text" else card_seq(vocab, c)
    x = seq[:-1]; y = seq[1:]; mask = [0] * len(x)
    for i in range(max(0, plen - 1), len(x)): mask[i] = 1
    return x, y, mask


def collate_mm(vocab, batch):
    xs, ys, ms = [], [], []
    for c in batch:
        x, y, m = make_item(vocab, c); xs.append(x); ys.append(y); ms.append(m)
    L = max(len(x) for x in xs)
    X = torch.full((len(xs), L), 0, dtype=torch.long); Y = torch.full((len(xs), L), 0, dtype=torch.long)
    M = torch.zeros((len(xs), L), dtype=torch.float32)
    for i, (x, y, m) in enumerate(zip(xs, ys, ms)):
        X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(m)] = torch.tensor(m)
    return X, Y, M


def label_loss(m, vocab, cards, device):
    X, Y, M = collate_mm(vocab, cards); X = X.to(device); Y = Y.to(device); M = M.to(device)
    with torch.no_grad():
        logits = m(X); sel = M.reshape(-1) > 0
        return round(float(F.cross_entropy(logits.reshape(-1, 512)[sel], Y.reshape(-1)[sel]).detach().cpu()), 4)


def greedy_label(m, vocab, inv, c, device, max_new=60):
    m.eval(); tag = TAGS[c["modality"]]
    ids = [1, tag] + [VALS[int(v) % 4] for v in c["tokens"]] + [3]; pref = len(ids)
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
    music, image, video, text = load_all()
    vocab, extras = build_vocab(music, image, video, text); inv = {v: k for k, v in vocab.items()}
    all_cards = {"music": music, "image": image, "video": video, "text": text}
    train_by = {k: [c for c in v if c.get("split", "train") == "train"] for k, v in all_cards.items()}
    dev_by = {k: [c for c in v if c.get("split") == "dev"] for k, v in all_cards.items()}
    print("counts train", {k: len(v) for k, v in train_by.items()}, "dev", {k: len(v) for k, v in dev_by.items()}, "extras", len(extras), flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(512); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1MM v3 expanded curriculum v2 feed; train labels readback mostly memorization; music dev same-track segments not independent; toy; NOT AGI/LLM",
           "pre_registration": "L1MM-喂食-v3-pre-registration-20261221.md", "device": str(device), "params": params,
           "counts_train": {k: len(v) for k, v in train_by.items()}, "counts_dev": {k: len(v) for k, v in dev_by.items()},
           "extras": len(extras), "steps": STEPS, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(512).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time()
        losses = []
        for step in range(STEPS):
            batch = []
            for k in ("text", "music", "image", "video"):
                batch += [rng.choice(train_by[k]) for _ in range(BATCH_PER_MOD)]
            X, Y, M = collate_mm(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
            logits = m(X); sel = M.reshape(-1) > 0
            loss = F.cross_entropy(logits.reshape(-1, 512)[sel], Y.reshape(-1)[sel])
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        tr = label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in train_by[k]], device)
        dv = label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in dev_by[k]], device)
        tr_mean = round((tr["music"]["exact"] + tr["image"]["exact"] + tr["video"]["exact"]) / 3, 4)
        dv_mean = round((dv["music"]["exact"] + dv["image"]["exact"] + dv["video"]["exact"]) / 3, 4)
        text_train = label_loss(m, vocab, train_by["text"], device); text_dev = label_loss(m, vocab, dev_by["text"], device)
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
