# -*- coding: utf-8 -*-
"""asst_cat_draw.py — “给小家伙看猫”：
源图 G:\\_memory\\album-art\\Classy_Kitty.jpg（猫+礼帽，复杂插画）；
裁出猫区域（asst_cat_crop.png，前面已裁好），转 32×32 黑白位图（阈值 150），
同构小 Transformer（V=8, MAXLEN=1060, D=64, 2层, 4头）学 “画猫” → 1024 位，
训完贪心解码，跟目标位图比 IoU / 位准确，存对比图。
输出：asst_cat_draw_weights.pt / asst_cat_draw_results.json / asst_cat_draw_compare.png
"""
import json, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CROP = os.path.join(HERE, "asst_cat_crop.png")
OUT_W = os.path.join(HERE, "asst_cat_draw_weights.pt")
OUT_R = os.path.join(HERE, "asst_cat_draw_results.json")
OUT_IMG = os.path.join(HERE, "asst_cat_draw_compare.png")

PAD, BOS, EOS, SEP = 0, 1, 2, 3
MAXLEN = 1060
D, LAYERS, HEADS, FF = 64, 2, 4, 128
STEPS = 2000
LR = 1e-3
SEED = 20261221
THRESH = 150

def load_bits():
    im = Image.open(CROP).convert("L")
    a = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.float32)
    bits = (a < THRESH).astype(np.int32).flatten()
    return bits, a

def build_vocab():
    chars = sorted(set("画猫") | set("01"))
    vocab = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<sep>": SEP}
    for i, c in enumerate(chars, start=4):
        vocab[c] = i
    return vocab

class CatGPT(nn.Module):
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
        h = self.tok(ids) + self.typ(torch.ones_like(ids)) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h)

def main():
    torch.manual_seed(SEED); random.seed(SEED)
    bits, gray = load_bits()
    target = "".join(str(int(b)) for b in bits)
    vocab = build_vocab(); inv = {v: k for k, v in vocab.items()}; V = len(vocab)
    prompt = "画猫"
    pids = [vocab[c] for c in prompt]
    ans = [vocab[c] for c in target]
    seq = [BOS] + pids + [SEP] + ans + [EOS]
    plen = 1 + len(pids) + 1
    print("V", V, "seq_len", len(seq), "target ink", int(sum(bits)), flush=True)
    X = torch.tensor(seq[:-1]); Y = torch.tensor(seq[1:])
    M = torch.zeros(len(X)); M[plen - 1:] = 1.0
    m = CatGPT(V)
    print("params", sum(p.numel() for p in m.parameters()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    t0 = time.time(); trace = []
    for step in range(1, STEPS + 1):
        logits = m(X[None])
        loss = F.cross_entropy(logits[0], Y, reduction="none")
        loss = (loss * M).sum() / M.sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 200 == 0:
            print("step", step, "loss", round(float(loss), 4), "sec", round(time.time() - t0, 1), flush=True)
            trace.append({"step": step, "loss": round(float(loss), 4)})
    # greedy decode
    m.eval()
    ids = [BOS] + pids + [SEP]
    with torch.no_grad():
        for _ in range(1024):
            x = torch.tensor([ids]); nxt = int(m(x)[0, -1].argmax())
            if nxt == EOS: break
            ids.append(nxt)
    gen = "".join(inv[i] for i in ids[1 + len(pids) + 1:])
    g = [1 if c == "1" else 0 for c in gen[:1024]]
    g += [0] * (1024 - len(g))
    t = bits.tolist()
    bit_acc = sum(1 for a, b in zip(g, t) if a == b) / 1024
    inter = sum(1 for a, b in zip(g, t) if a == 1 and b == 1)
    uni = sum(1 for a, b in zip(g, t) if a == 1 or b == 1)
    iou = inter / uni if uni else 0.0
    # compare image: target | drawn, upscaled 320
    timg = Image.fromarray((np.array(t).reshape(32, 32) * 255).astype(np.uint8)).resize((320, 320), Image.NEAREST)
    gimg = Image.fromarray((np.array(g).reshape(32, 32) * 255).astype(np.uint8)).resize((320, 320), Image.NEAREST)
    cc = Image.new("L", (660, 340), 40)
    cc.paste(timg, (5, 10)); cc.paste(gimg, (335, 10))
    cc.save(OUT_IMG)
    res = {"note": "cat draw: Classy_Kitty cat crop -> 32x32 binary (th=150) -> prompt '画猫' -> 1024 bits; memorize test; not AGI",
           "source": r"G:\_memory\album-art\Classy_Kitty.jpg", "params": sum(p.numel() for p in m.parameters()),
           "seq_len": len(seq), "steps": STEPS, "elapsed_s": round(time.time() - t0, 1),
           "target_ink": int(sum(t)), "gen_len": len(gen), "gen_ink": int(sum(g)),
           "bit_acc": round(bit_acc, 4), "iou": round(iou, 4), "exact": gen[:1024] == target,
           "loss_trace": trace}
    torch.save({"state_dict": m.state_dict(), "V": V, "MAXLEN": MAXLEN, "vocab": vocab}, OUT_W)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
