# -*- coding: utf-8 -*-
"""L1MM 喂食 smoke：扩展多模态教材 v1（音乐 24-band / 图片 8x8 / 视频 4帧RGB / 长文本 chunk）喂给 L1 架构。
教材已落盘在 教材/扩展/；本脚本只做多模态喂食 smoke（不是泛化/大模型/AGI 声明）。"""
import json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT, collate, OUT_V

EXT = os.path.join(ROOT, "教材", "扩展")
OUT_R = os.path.join(HERE, "asst_school_L1mm_feed_results.json")
OUT_W = os.path.join(HERE, "asst_school_L1mm_feed_weights.pt")
BATCH_PER_MOD = 2; STEPS = 400; LR = 5e-4; SEED = 20261221
TXT, IMG, MUS, VID = 384, 385, 386, 387
VALS = [400, 401, 402, 403]


def load_all():
    music = json.load(open(os.path.join(EXT, "music_cards.json"), encoding="utf-8"))["cards"]
    image = json.load(open(os.path.join(EXT, "image_cards.json"), encoding="utf-8"))["cards"]
    video = json.load(open(os.path.join(EXT, "video_cards.json"), encoding="utf-8"))["cards"]
    text = json.load(open(os.path.join(EXT, "text_cards.json"), encoding="utf-8"))["cards"]
    return music, image, video, text


def build_vocab(music, image, video, text):
    l0 = json.load(open(OUT_V, encoding="utf-8"))["vocab"]
    vocab = dict(l0)
    extras = set()
    for cards in (music, image, video):
        for c in cards:
            extras |= {ch for ch in str(c.get("title", "")) if ch not in vocab}
    for c in text:
        extras |= {ch for ch in c["text"] if ch not in vocab}
    # L0 词表 0..325；extras 放 326..383；special 384+；value 400..403
    nxt = 326
    for ch in sorted(extras):
        if nxt >= 384: break
        vocab[ch] = nxt; nxt += 1
    return vocab, sorted(extras)


def card_seq(vocab, c):
    tag = {"music": MUS, "image": IMG, "video": VID}[c["modality"]]
    seq = [1, tag] + [VALS[int(v) % 4] for v in c["tokens"]] + [3]  # BOS tag vals SEP
    title = "".join(ch for ch in str(c["title"]) if ch in vocab)
    if not title: title = c["id"]
    title_ids = [vocab[ch] for ch in title if ch in vocab]
    seq += title_ids + [2]  # title EOS
    plen = 2 + len(c["tokens"]) + 1  # mask starts at answer first token? use L1 convention below
    return seq, plen


def text_seq(vocab, c):
    ids = [vocab.get(ch, 0) for ch in c["text"]]
    seq = [1] + ids  # BOS + text; predict text tokens
    return seq, 1  # mask all positions after BOS


def make_item(vocab, c):
    seq, plen = text_seq(vocab, c) if c["modality"] == "text" else card_seq(vocab, c)
    x = seq[:-1]; y = seq[1:]
    mask = [0] * len(x)
    for i in range(max(0, plen - 1), len(x) if c["modality"] != "text" else len(x)):
        mask[i] = 1
    return x, y, mask


def collate_mm(vocab, batch):
    xs, ys, ms = [], [], []
    for c in batch:
        x, y, m = make_item(vocab, c); xs.append(x); ys.append(y); ms.append(m)
    L = max(len(x) for x in xs); V = 512
    X = torch.full((len(xs), L), 0, dtype=torch.long); Y = torch.full((len(xs), L), 0, dtype=torch.long)
    M = torch.zeros((len(xs), L), dtype=torch.float32)
    for i, (x, y, m) in enumerate(zip(xs, ys, ms)):
        X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(m)] = torch.tensor(m)
    return X, Y, M


def modality_losses(m, vocab, all_cards, device):
    out = {}
    for name, cards in all_cards.items():
        xs, ys, ms = [], [], []
        for c in cards:
            x, y, mm = make_item(vocab, c); xs.append(x); ys.append(y); ms.append(mm)
        X, Y, M = collate_mm(vocab, cards)
        # 仅对模态内短序列评估；按长度分批避免大 padding
        X = X.to(device); Y = Y.to(device); M = M.to(device)
        with torch.no_grad():
            logits = m(X); sel = M.reshape(-1) > 0
            if int(sel.sum()) == 0: out[name] = None; continue
            loss = F.cross_entropy(logits.reshape(-1, 512)[sel], Y.reshape(-1)[sel])
        out[name] = round(float(loss.detach().cpu()), 4)
    return out


def main():
    music, image, video, text = load_all()
    vocab, extras = build_vocab(music, image, video, text)
    all_cards = {"music": music, "image": image, "video": video, "text": text}
    train_by = {k: [c for c in v if c.get("split", "train") == "train"] for k, v in all_cards.items()}
    dev_by = {k: [c for c in v if c.get("split") == "dev"] for k, v in all_cards.items()}
    print("V512, extras", len(extras), "train", {k: len(v) for k, v in train_by.items()}, "dev", {k: len(v) for k, v in dev_by.items()}, flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback", ex, flush=True)
    torch.manual_seed(SEED); rng = random.Random(SEED)
    m = SchoolL1GPT(512).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
    before_train = modality_losses(m, vocab, train_by, device)
    before_dev = modality_losses(m, vocab, dev_by, device)
    print("before_train", before_train, "before_dev", before_dev, flush=True)
    t0 = time.time(); hist = []
    for step in range(1, STEPS + 1):
        batch = []
        for k in ("text", "music", "image", "video"):
            batch += [rng.choice(train_by[k]) for _ in range(BATCH_PER_MOD)]
        X, Y, M = collate_mm(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
        logits = m(X); sel = M.reshape(-1) > 0
        loss = F.cross_entropy(logits.reshape(-1, 512)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == STEPS:
            hist.append({"step": step, "loss": round(float(loss.detach().cpu()), 4)})
            print("step", step, "loss", hist[-1]["loss"], "sec", round(time.time() - t0, 1), flush=True)
    after_train = modality_losses(m, vocab, train_by, device)
    after_dev = modality_losses(m, vocab, dev_by, device)
    res = {"note": "L1MM feed smoke: L1 6.8M architecture, V=512 extended tokens; fed music/image/video/text cards; NOT generalization/large-model/AGI",
           "seed": SEED, "steps": STEPS, "batch_per_mod": BATCH_PER_MOD, "lr": LR, "elapsed_s": round(time.time() - t0, 1),
           "counts_train": {k: len(v) for k, v in train_by.items()}, "counts_dev": {k: len(v) for k, v in dev_by.items()},
           "extras_in_vocab": len(extras), "before_train": before_train, "after_train": after_train,
           "before_dev": before_dev, "after_dev": after_dev, "loss_trace": hist,
           "note_limits": "图片/音乐/视频 label 解码未做；仅验证四模态 token 喂入与 loss 下降；dev 只有 6/2/3/30，不可当泛化"}
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    torch.save({"state_dict": m.state_dict(), "V": 512, "vocab": vocab, "note": res["note"]}, OUT_W)
    print(json.dumps({k: res[k] for k in ("before_train", "after_train", "before_dev", "after_dev", "elapsed_s")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
