# -*- coding: utf-8 -*-
"""L1N d：6.8M 级模型 + 扩料中文故事/稿子（V=1306；dropout/weight decay）；toy。"""
import json, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); EXT = os.path.join(ROOT, "教材", "扩展", "v7")
sys.path.insert(0, HERE)
from asst_school_novel_b import chunks_for, to_tensor

OUT_R = os.path.join(HERE, "asst_school_novel_e_rep_results.json")
D, LAYERS, HEADS, FF, MAXLEN = 300, 6, 4, 1200, 512
STEPS = 200; BATCH = 8; LR = 5e-4; SEQ = 128; STRIDE = 32; DROP = 0.30; WD = 5e-2
SEEDS = [20261224, 20261225, 20261226]


class MidGPT(nn.Module):
    def __init__(self, V):
        super().__init__(); self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=HEADS, dim_feedforward=FF,
                                                               dropout=DROP, batch_first=True, activation="gelu") for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
    def forward(self, ids):
        dev = ids.device; B, L = ids.shape
        h = self.tok(ids) + self.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


def main():
    data = json.load(open(os.path.join(EXT, "novel_v2_cards.json"), encoding="utf-8"))
    vocab = json.load(open(os.path.join(EXT, "novel_v2_vocab.json"), encoding="utf-8"))["vocab"]
    V = len(vocab); tr, dv = [], []
    for c in data["cards"]:
        ch = chunks_for(c["text"], vocab)
        (tr if c["split"] == "train" else dv).extend(ch)
    Ttr = to_tensor(tr); Tdv = to_tensor(dv)
    counts = torch.zeros(V, dtype=torch.float32)
    for c in tr:
        for x in c: counts[x] += 1
    prob = (counts + 1e-6) / (counts.sum() + 1e-6 * V)
    uni_ce = float(-(counts / max(1.0, float(counts.sum()))) @ torch.log(prob))
    print("V", V, "train_chunks", len(tr), "dev_chunks", len(dv), "unigram", round(uni_ce, 4), flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = MidGPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1N-e replication seeds 20261224/25/26; 6.8M-level model + expanded Chinese docs; strong dropout .30 / wd .05 / 200 steps; toy; NOT AGI/LLM",
           "pre_registration": "L1Ne-复现-pre-registration-20261221.md", "device": str(device), "params": params,
           "V": V, "train_chunks": len(tr), "dev_chunks": len(dv), "unigram_ce": round(uni_ce, 4),
           "steps": STEPS, "stride": STRIDE, "dropout": DROP, "weight_decay": WD, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = MidGPT(V).to(device); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); t0 = time.time(); losses = []
        for step in range(STEPS):
            idx = torch.randint(0, len(Ttr), (BATCH,))
            x = Ttr[idx, :-1].to(device); y = Ttr[idx, 1:].to(device)
            loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        m.eval(); dl = []
        with torch.no_grad():
            for i in range(0, len(Tdv), 8):
                x = Tdv[i:i + 8, :-1].to(device); y = Tdv[i:i + 8, 1:].to(device)
                dl.append(float(F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).detach().cpu()))
        dev_ce = round(sum(dl) / len(dl), 4); passed = bool(dev_ce < uni_ce); all_pass = all_pass and passed
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss_last": round(losses[-1], 4),
                            "train_loss_mean_last16": round(sum(losses[-16:]) / 16, 4), "dev_ce": dev_ce,
                            "unigram_ce": round(uni_ce, 4), "passed_seed": passed})
        print("SEED_DONE", seed, res["runs"][-1], flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_dev_ce"] = round(sum(r["dev_ce"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "unigram_ce", "mean_dev_ce", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
