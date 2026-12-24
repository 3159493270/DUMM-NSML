# -*- coding: utf-8 -*-
"""asst_cat_delayed.py: give cat image -> hide it -> run distractor rounds -> ask '画猫' again.
Loads existing CatGPT cat-memory weights, extends vocab for distractor prompts, trains distractors only (cat hidden),
probes cat after each 200-distractor-step round. Records bit_acc/IoU/exact by round.
Pre-registered: DLMPA-CatDelayed-预注册-20261221.md. Memory retention test; not AGI."""
import json, os, sys, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CAT = os.path.join(HERE, "asst_cat_crop.png")
WEIGHTS = os.path.join(HERE, "asst_cat_draw_weights.pt")
OUT = os.path.join(HERE, "asst_cat_delayed_results.json")
MAT = os.path.join(ROOT, "materials_v12", "images")
PAD, BOS, EOS, SEP = 0, 1, 2, 3
MAXLEN, D, LAYERS, HEADS, FF = 1060, 64, 2, 4, 128
THRESH = 150
ROUNDS, STEPS_PER_ROUND = 5, 200
LR = 1e-3
SEED = 20261221


def bits_from(path, size=32):
    im = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    bits = (a < THRESH).astype(np.int32).flatten()
    return bits


def target_str(bits): return "".join(str(int(b)) for b in bits)


class CatGPT(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.typ = nn.Embedding(4, D); self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=D, nhead=HEADS, dim_feedforward=FF,
                                       dropout=0.0, batch_first=True, activation="gelu")
            for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
    def forward(self, ids):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(torch.ones_like(ids)) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


@torch.no_grad()
def draw(model, prompt, vocab, inv, max_new=1024):
    model.eval()
    ids = [BOS] + [vocab[c] for c in prompt] + [SEP]
    for _ in range(max_new):
        x = torch.tensor([ids]); nxt = int(model(x)[0, -1].argmax())
        if nxt == EOS: break
        ids.append(nxt)
    gen = "".join(inv[i] for i in ids[1 + len(prompt) + 1:])
    return gen


def score(gen, target):
    g = [1 if c == "1" else 0 for c in gen[:1024]]; t = [1 if c == "1" else 0 for c in target[:1024]]
    g += [0] * (1024 - len(g)); t += [0] * (1024 - len(t))
    bit_acc = sum(a == b for a, b in zip(g, t)) / 1024
    inter = sum(a == 1 and b == 1 for a, b in zip(g, t))
    uni = sum(a == 1 or b == 1 for a, b in zip(g, t))
    return round(bit_acc, 4), round(inter / uni if uni else 0.0, 4), gen[:1024] == target[:1024]


def train_task(model, opt, prompt, target, vocab, steps):
    seq = [BOS] + [vocab[c] for c in prompt] + [SEP] + [vocab[c] for c in target] + [EOS]
    X = torch.tensor(seq[:-1])[None]; Y = torch.tensor(seq[1:])[None]
    plen = 1 + len(prompt) + 1
    m = torch.zeros(len(seq) - 1); m[plen - 1:] = 1.0; m = m[None]
    model.train(); total = 0.0
    for _ in range(steps):
        logits = model(X); loss = F.cross_entropy(logits[0], Y[0], reduction="none")
        loss = (loss * m[0]).sum() / m[0].sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        total += float(loss.detach())
    return total / steps


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    cat_bits = bits_from(CAT); cat_t = target_str(cat_bits)
    tasks = {"画猫": cat_t}
    tasks["画棋"] = target_str(bits_from(os.path.join(MAT, "checker_0.png")))
    tasks["画横"] = target_str(bits_from(os.path.join(MAT, "horizontal_0.png")))
    tasks["画竖"] = target_str(bits_from(os.path.join(MAT, "vertical_0.png")))
    old = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    old_vocab = old["vocab"]; old_inv = {v: k for k, v in old_vocab.items()}
    chars = sorted(set("".join(tasks.keys())) | set("01"))
    vocab = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<sep>": SEP}
    for i, c in enumerate(chars, start=4): vocab[c] = i
    inv = {v: k for k, v in vocab.items()}
    model = CatGPT(len(vocab))
    sd = model.state_dict(); osd = old["state_dict"]
    for k in ("typ.weight", "pos.weight", "layers.0.norm1.weight", "layers.0.norm2.weight",
              "layers.1.norm1.weight", "layers.1.norm2.weight"):
        if k in osd: sd[k] = osd[k].clone()
    for k in sd:
        if k.startswith("layers.") and k in osd: sd[k] = osd[k].clone()
    # copy shared token rows by string identity
    for tok, oid in old_vocab.items():
        if tok in vocab:
            nid = vocab[tok]; sd["tok.weight"][nid] = osd["tok.weight"][oid].clone(); sd["head.weight"][nid] = osd["head.weight"][oid].clone()
    model.load_state_dict(sd)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    print("vocab", vocab, "params", sum(p.numel() for p in model.parameters()), flush=True)
    # round 0: cat already memorized; verify
    g0 = draw(model, "画猫", vocab, inv); b0, i0, e0 = score(g0, tasks["画猫"])
    print("cat round 0", b0, i0, e0, flush=True)
    records = [{"round": 0, "cat_bit_acc": b0, "cat_iou": i0, "cat_exact": e0, "distractor_steps": 0}]
    t0 = time.time()
    distractor_names = ["画棋", "画横", "画竖"]
    for rnd in range(1, ROUNDS + 1):
        names = [distractor_names[(rnd + k) % 3] for k in range(3)]
        losses = [train_task(model, opt, n, tasks[n], vocab, STEPS_PER_ROUND) for n in names]
        g = draw(model, "画猫", vocab, inv); b, i, e = score(g, tasks["画猫"])
        rec = {"round": rnd, "cat_bit_acc": b, "cat_iou": i, "cat_exact": e,
               "distractor_steps": STEPS_PER_ROUND * 3, "distractor_train_loss": [round(x, 4) for x in losses],
               "distractors": names}
        records.append(rec)
        print(f"round {rnd}: cat bit_acc {b} iou {i} exact {e} losses {rec['distractor_train_loss']}", flush=True)
    # final distractor check (show it did learn distractors)
    final_dist = {}
    for n in distractor_names:
        g = draw(model, n, vocab, inv); final_dist[n] = {"bit_acc": score(g, tasks[n])[0], "iou": score(g, tasks[n])[1]}
    res = {"note": "cat image held in weights; cat hidden after round 0; distractor prompts trained 200 steps x3 per round; cat probed after each round; memory retention test",
           "pre_registration": "DLMPA-CatDelayed-预注册-20261221.md",
           "source_cat": "asst_cat_crop.png", "rounds": ROUNDS, "distractor_steps_per_round": STEPS_PER_ROUND * 3,
           "records": records, "final_distractor_check": final_dist, "elapsed_s": round(time.time() - t0, 1)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"records": records, "final_distractor_check": final_dist, "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
