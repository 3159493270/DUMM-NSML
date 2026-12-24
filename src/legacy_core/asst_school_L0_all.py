# -*- coding: utf-8 -*-
"""asst_school_L0_all.py — 小家伙上学 day1（合并版 L0 行为线）：
教材 = 家谱 26 题 + 对话 28 对 + 自介 + 8 张简笔画(16×16 位图) + 2 首哼曲(音符名串)。
char-level 小 Transformer，下一 token 预测；训完贪心解码。
输出：asst_school_L0_all_weights.pt / asst_school_L0_all_vocab.json / asst_school_L0_all_results.json
     + asst_school_L0_all_sketches/*.png 和拼图 asst_school_L0_all_sketches.png
note：L0 行为线（同一套教材，非泛化测试；不是 AGI）。
"""
import json, os, sys, time, random, difflib
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEACH = os.path.join(ROOT, "教材")
OUT_W = os.path.join(HERE, "asst_school_L0_all_weights.pt")
OUT_V = os.path.join(HERE, "asst_school_L0_all_vocab.json")
OUT_R = os.path.join(HERE, "asst_school_L0_all_results.json")
OUT_SK = os.path.join(HERE, "asst_school_L0_all_sketches")

PAD, BOS, EOS, SEP = 0, 1, 2, 3
MAXLEN = 320
D, LAYERS, HEADS, FF = 64, 2, 4, 128
STEPS = 5000
BATCH = 32
LR = 1e-3
SEED = 20261221

def norm(s):
    return s.replace("\n", "").replace("\r", "")

def downsample16(pix):
    """32x32 binary list -> 16x16 binary list (2x2 max pool)."""
    out = []
    for y in range(16):
        for x in range(16):
            a = pix[(2*y)*32 + 2*x]
            b = pix[(2*y)*32 + 2*x + 1]
            c = pix[(2*y+1)*32 + 2*x]
            d = pix[(2*y+1)*32 + 2*x + 1]
            out.append(1 if (a or b or c or d) else 0)
    return out

def load_entries():
    entries = []
    qa = json.load(open(os.path.join(TEACH, "qa_家谱与来历.json"), encoding="utf-8"))
    dl = json.load(open(os.path.join(TEACH, "dialogue.json"), encoding="utf-8"))
    si = open(os.path.join(TEACH, "self_intro.txt"), encoding="utf-8").read().strip()
    for q in qa["questions"]:
        entries.append({"kind": "qa", "prompt": norm(q["q"]), "answer": norm(q["a"]),
                        "must_contain": q.get("must_contain", [])})
    for p in dl["pairs"]:
        entries.append({"kind": "dlg", "prompt": norm(p["q"]), "answer": norm(p["a"]), "must_contain": []})
    entries.append({"kind": "self", "prompt": "介绍一下你自己", "answer": norm(si), "must_contain": []})
    # sketches
    sk = json.load(open(os.path.join(TEACH, "sketches", "sketches.json"), encoding="utf-8"))
    for s in sk["sketches"]:
        bits = downsample16(s["pixels"])
        entries.append({"kind": "sketch", "prompt": "画" + s["label"], "answer": "".join(str(b) for b in bits),
                        "label": s["label"], "must_contain": []})
    # tunes
    tu = json.load(open(os.path.join(TEACH, "tunes", "tunes.json"), encoding="utf-8"))
    for t in tu["tunes"]:
        note_str = " ".join(n[0] for n in t["notes"])
        entries.append({"kind": "tune", "prompt": "哼" + t["title"], "answer": note_str,
                        "label": t["title"], "must_contain": []})
    return entries

def build_vocab(entries):
    chars = set()
    for e in entries:
        chars |= set(e["prompt"]) | set(e["answer"])
    chars = sorted(c for c in chars if c not in "\n\r\t")
    vocab = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<sep>": SEP}
    for i, c in enumerate(chars, start=4):
        vocab[c] = i
    return vocab

class SchoolGPT(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.tok = nn.Embedding(V, D)
        self.typ = nn.Embedding(4, D)
        self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=D, nhead=HEADS, dim_feedforward=FF,
                                       dropout=0.0, batch_first=True, activation="gelu")
            for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)

    def forward(self, ids):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(torch.ones_like(ids)) + self.pos(torch.arange(L, device=ids.device))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=ids.device), diagonal=1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h)

def enc(vocab, s):
    return [vocab[c] for c in norm(s) if c in vocab]

def make_seq(vocab, e):
    p = enc(vocab, e["prompt"]); a = enc(vocab, e["answer"])
    seq = [BOS] + p + [SEP] + a + [EOS]
    plen = 1 + len(p) + 1
    return seq, plen

def collate(vocab, batch):
    xs, ys, ms = [], [], []
    for e in batch:
        seq, plen = make_seq(vocab, e)
        x = seq[:-1]; y = seq[1:]
        m = [0] * len(x)
        for i in range(plen - 1, len(x)):
            m[i] = 1
        xs.append(x); ys.append(y); ms.append(m)
    L = max(len(x) for x in xs)
    X = torch.full((len(xs), L), PAD, dtype=torch.long)
    Y = torch.full((len(xs), L), PAD, dtype=torch.long)
    M = torch.zeros((len(xs), L), dtype=torch.float32)
    for i, (x, y, m) in enumerate(zip(xs, ys, ms)):
        X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(m)] = torch.tensor(m)
    return X, Y, M

def greedy(m, vocab, inv, prompt, max_new=300):
    m.eval()
    pids = enc(vocab, prompt)
    ids = [BOS] + pids + [SEP]
    with torch.no_grad():
        for _ in range(max_new):
            if len(ids) >= MAXLEN:
                break
            x = torch.tensor([ids], dtype=torch.long)
            nxt = int(m(x)[0, -1].argmax())
            if nxt == EOS:
                break
            ids.append(nxt)
    return "".join(inv[i] for i in ids[1 + len(pids) + 1:])

def evaluate(m, vocab, inv, entries):
    m.eval()
    out = {"qa": {"n": 0, "exact": 0, "must": 0, "wrong": []},
           "dlg": {"n": 0, "exact": 0, "wrong": []},
           "self": {"ratio": 0.0, "gen": ""},
           "sketch": {"n": 0, "exact": 0, "iou_mean": 0.0, "items": []},
           "tune": {"n": 0, "exact": 0, "note_acc_mean": 0.0, "items": []}}
    ious = []; naccs = []
    for e in entries:
        pred = greedy(m, vocab, inv, e["prompt"])
        k = e["kind"]
        if k == "self":
            out["self"]["ratio"] = round(difflib.SequenceMatcher(None, pred, e["answer"]).ratio(), 4)
            out["self"]["gen"] = pred[:300]
        elif k == "qa":
            ex = pred.strip() == e["answer"].strip()
            out["qa"]["n"] += 1; out["qa"]["exact"] += int(ex)
            mc = all(c in pred for c in e["must_contain"]) if e["must_contain"] else ex
            out["qa"]["must"] += int(mc)
            if not ex and len(out["qa"]["wrong"]) < 8:
                out["qa"]["wrong"].append({"q": e["prompt"], "want": e["answer"], "got": pred})
        elif k == "dlg":
            ex = pred.strip() == e["answer"].strip()
            out["dlg"]["n"] += 1; out["dlg"]["exact"] += int(ex)
            if not ex and len(out["dlg"]["wrong"]) < 8:
                out["dlg"]["wrong"].append({"q": e["prompt"], "want": e["answer"], "got": pred})
        elif k == "sketch":
            out["sketch"]["n"] += 1
            ex = pred == e["answer"]
            out["sketch"]["exact"] += int(ex)
            a = [c == "1" for c in e["answer"]]; b = [c == "1" for c in pred[:len(e["answer"])]]
            if len(b) < len(a):
                b += [False] * (len(a) - len(b))
            inter = sum(1 for x, y in zip(a, b) if x and y)
            uni = sum(1 for x, y in zip(a, b) if x or y)
            iou = (inter / uni) if uni else 1.0
            ious.append(iou)
            out["sketch"]["items"].append({"label": e["label"], "exact": ex, "iou": round(iou, 3),
                                           "pred": pred[:300], "len": len(pred)})
        elif k == "tune":
            out["tune"]["n"] += 1
            ex = pred.strip() == e["answer"].strip()
            out["tune"]["exact"] += int(ex)
            pa = pred.strip().split(); ea = e["answer"].split()
            hit = sum(1 for x, y in zip(pa, ea) if x == y)
            acc = hit / max(len(ea), 1)
            naccs.append(acc)
            out["tune"]["items"].append({"label": e["label"], "exact": ex, "note_acc": round(acc, 3),
                                         "want_len": len(ea), "got_len": len(pa), "got_head": " ".join(pa[:12])})
    if ious: out["sketch"]["iou_mean"] = round(sum(ious) / len(ious), 4)
    if naccs: out["tune"]["note_acc_mean"] = round(sum(naccs) / len(naccs), 4)
    return out

def render_sketches(eval_out):
    from PIL import Image
    os.makedirs(OUT_SK, exist_ok=True)
    tiles = []
    fname = {"家": "house", "鱼": "fish", "鲸": "whale", "灯": "lamp", "门": "door", "船": "boat", "树": "tree", "太阳": "sun"}
    for it in eval_out["sketch"]["items"]:
        bits = it["pred"][:256]
        bits = bits + "0" * (256 - len(bits))
        im = Image.new("L", (16, 16), 0)
        px = im.load()
        for i, ch in enumerate(bits):
            if ch == "1":
                px[i % 16, i // 16] = 255
        im = im.resize((160, 160), Image.NEAREST)
        im.save(os.path.join(OUT_SK, fname.get(it["label"], it["label"]) + ".png"))
        tiles.append(im)
    if tiles:
        cc = Image.new("L", (160 * 4, 160 * 2), 0)
        for i, t in enumerate(tiles):
            cc.paste(t, ((i % 4) * 160, (i // 4) * 160))
        cc.save(os.path.join(HERE, "asst_school_L0_all_sketches.png"))

def main():
    torch.manual_seed(SEED); random.seed(SEED)
    entries = load_entries()
    vocab = build_vocab(entries)
    inv = {v: k for k, v in vocab.items()}
    V = len(vocab)
    print("entries", len(entries), "V", V, "max_seq", max(len(make_seq(vocab, e)[0]) for e in entries), flush=True)
    json.dump({"vocab": vocab}, open(OUT_V, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    m = SchoolGPT(V)
    print("params", sum(p.numel() for p in m.parameters()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    rng = random.Random(SEED)
    t0 = time.time(); hist = []
    for step in range(1, STEPS + 1):
        batch = [rng.choice(entries) for _ in range(BATCH)]
        X, Y, M = collate(vocab, batch)
        logits = m(X)
        loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none")
        loss = (loss * M.reshape(-1)).sum() / M.sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 1000 == 0:
            print("step", step, "loss", round(float(loss), 4), "sec", round(time.time() - t0, 1), flush=True)
            hist.append({"step": step, "loss": round(float(loss), 4)})
    ev = evaluate(m, vocab, inv, entries)
    res = {"note": "L0 all (behavior line) — text QA/dialogue/self + 8 sketches(16x16) + 2 tunes(note-name strings); same teaching set; NOT generalization/AGI",
           "entries": len(entries), "vocab_size": V, "params": sum(p.numel() for p in m.parameters()),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seed": SEED, "elapsed_s": round(time.time() - t0, 1),
           "loss_trace": hist, "eval": ev}
    torch.save({"state_dict": m.state_dict(), "V": V, "D": D, "LAYERS": LAYERS, "HEADS": HEADS,
                "MAXLEN": MAXLEN, "vocab": vocab}, OUT_W)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    try:
        render_sketches(ev)
    except Exception as ex:
        print("render_sketches failed:", ex, flush=True)
    print(json.dumps({"params": res["params"], "elapsed_s": res["elapsed_s"],
         "qa": [ev["qa"]["exact"], ev["qa"]["n"]], "dlg": [ev["dlg"]["exact"], ev["dlg"]["n"]],
         "self": ev["self"]["ratio"], "sketch_exact": [ev["sketch"]["exact"], ev["sketch"]["n"]],
         "sketch_iou": ev["sketch"]["iou_mean"], "tune_exact": [ev["tune"]["exact"], ev["tune"]["n"]],
         "tune_acc": ev["tune"]["note_acc_mean"]}, ensure_ascii=False), flush=True)
    print("saved", OUT_W, flush=True)

if __name__ == "__main__":
    main()
