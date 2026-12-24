# -*- coding: utf-8 -*-
"""run.py — 小家伙 v0.1（L0 行为线）：加载权重、跑一条、复现 65 条。
用法：python run.py --prompt "画太阳"   /   python run.py --eval
"""
import argparse, json, os, difflib
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights", "asst_school_L0_all_weights.pt")
DATA = os.path.join(HERE, "data")
PAD, BOS, EOS, SEP = 0, 1, 2, 3

class SchoolGPT(nn.Module):
    def __init__(self, V, D=64, LAYERS=2, HEADS=4, FF=128, MAXLEN=320):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.typ = nn.Embedding(4, D)
        self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=HEADS,
            dim_feedforward=FF, dropout=0.0, batch_first=True, activation="gelu") for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
        self.maxlen = MAXLEN
    def forward(self, ids):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(torch.ones_like(ids)) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h)

def load():
    ck = torch.load(WEIGHTS, map_location="cpu")
    m = SchoolGPT(ck["V"], ck.get("D", 64), ck.get("LAYERS", 2), ck.get("HEADS", 4), MAXLEN=ck.get("MAXLEN", 320))
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["vocab"], ck.get("MAXLEN", 320)

def enc(vocab, s):
    return [vocab[c] for c in s.replace("\n", "").replace("\r", "") if c in vocab]

def greedy(m, vocab, inv, prompt, maxlen, max_new=300):
    ids = [BOS] + enc(vocab, prompt) + [SEP]
    with torch.no_grad():
        for _ in range(max_new):
            if len(ids) >= maxlen: break
            nxt = int(m(torch.tensor([ids]))[0, -1].argmax())
            if nxt == EOS: break
            ids.append(nxt)
    return "".join(inv[i] for i in ids[1 + len(enc(vocab, prompt)) + 1:])

def ds16(pix):
    out = []
    for y in range(16):
        for x in range(16):
            out.append(1 if (pix[(2*y)*32+2*x] or pix[(2*y)*32+2*x+1] or pix[(2*y+1)*32+2*x] or pix[(2*y+1)*32+2*x+1]) else 0)
    return out

def load_entries():
    E = []
    qa = json.load(open(os.path.join(DATA, "qa_家谱与来历.json"), encoding="utf-8"))
    for q in qa["questions"]:
        E.append({"kind": "qa", "prompt": q["q"], "answer": q["a"], "must": q.get("must_contain", [])})
    dl = json.load(open(os.path.join(DATA, "dialogue.json"), encoding="utf-8"))
    for a in dl["pairs"]:
        E.append({"kind": "dlg", "prompt": a["q"], "answer": a["a"], "must": []})
    si = open(os.path.join(DATA, "self_intro.txt"), encoding="utf-8").read().strip()
    si = si.replace("\n", "").replace("\r", "")
    E.append({"kind": "self", "prompt": "介绍一下你自己", "answer": si, "must": []})
    sk = json.load(open(os.path.join(DATA, "sketches", "sketches.json"), encoding="utf-8"))
    for s in sk["sketches"]:
        E.append({"kind": "sketch", "prompt": "画" + s["label"], "answer": "".join(str(b) for b in ds16(s["pixels"])),
                  "label": s["label"], "must": []})
    tu = json.load(open(os.path.join(DATA, "tunes", "tunes.json"), encoding="utf-8"))
    for t in tu["tunes"]:
        E.append({"kind": "tune", "prompt": "哼" + t["title"], "answer": " ".join(n[0] for n in t["notes"]), "must": []})
    return E

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt"); ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    m, vocab, maxlen = load(); inv = {v: k for k, v in vocab.items()}
    if a.prompt:
        print(greedy(m, vocab, inv, a.prompt, maxlen)); return
    if a.eval:
        E = load_entries(); res = {}
        for e in E:
            p = greedy(m, vocab, inv, e["prompt"], maxlen)
            k = e["kind"]
            if k == "sketch":
                res[k] = res.get(k, [0, 0]); res[k][1] += 1; res[k][0] += int(p == e["answer"])
            elif k == "self":
                import difflib
                res[k] = round(difflib.SequenceMatcher(None, p, e["answer"]).ratio(), 4)
            else:
                ok = p.strip() == e["answer"].strip()
                res[k] = res.get(k, [0, 0]); res[k][1] += 1; res[k][0] += int(ok)
        print(json.dumps(res, ensure_ascii=False))

if __name__ == "__main__":
    main()
