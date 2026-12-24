# -*- coding: utf-8 -*-
"""v35 / E1：动态权重 LoRA 增量 vs 冻结/无回放/全量更新（三阶段 A→B→C）。
修正：类别索引用全局 0..5（图像0-2，音频3-5）；训练用全部 120 个训练样本，不只用原型。
"""
import json, os, sys, hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_mm_memory_class import load

OUT = os.path.join(HERE, "v35_dynamic_weight_results.json")
CLS = 253; TEXT, IMG, AUD = 1, 2, 3; V = 256; D = 64; LAYERS = 2; HEADS = 4; FF = 128; MAXLEN = 16; R = 4; ALPHA = 8
MAPS = {"A": [240, 241, 242, 243, 244, 245],
        "B": [242, 244, 240, 245, 241, 243],
        "C": [245, 242, 243, 240, 244, 241]}


class TinyBlock(nn.Module):
    def __init__(self, use_lora):
        super().__init__(); self.use_lora = use_lora; self.scale = ALPHA / R
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.ln1 = nn.LayerNorm(D); self.ln2 = nn.LayerNorm(D)
        self.l1 = nn.Linear(D, FF); self.l2 = nn.Linear(FF, D)
        if use_lora:
            self.attnA = nn.Linear(D, R, bias=False); self.attnB = nn.Linear(R, D, bias=False)
            self.ffA1 = nn.Linear(D, R, bias=False); self.ffB1 = nn.Linear(R, FF, bias=False)
            self.ffA2 = nn.Linear(FF, R, bias=False); self.ffB2 = nn.Linear(R, D, bias=False)
            for mod in (self.attnB, self.ffB1, self.ffB2): nn.init.zeros_(mod.weight)
    def forward(self, x, mask):
        a, _ = self.attn(x, x, x, attn_mask=mask)
        if self.use_lora: a = a + self.scale * self.attnB(self.attnA(a))
        x = self.ln1(x + a)
        h = self.l1(x)
        if self.use_lora: h = h + self.scale * self.ffB1(self.ffA1(x))
        h = F.gelu(h)
        out = self.l2(h)
        if self.use_lora: out = out + self.scale * self.ffB2(self.ffA2(h))
        return self.ln2(x + out)


class TinyGPT(nn.Module):
    def __init__(self, use_lora):
        super().__init__(); self.use_lora = use_lora; self.scale = ALPHA / R
        self.tok = nn.Embedding(V, D); self.typ = nn.Embedding(9, D); self.pos = nn.Embedding(MAXLEN, D)
        self.blocks = nn.ModuleList([TinyBlock(use_lora) for _ in range(LAYERS)])
        self.ln = nn.LayerNorm(D); self.head = nn.Linear(D, V)
        if use_lora:
            self.headA = nn.Linear(D, R, bias=False); self.headB = nn.Linear(R, V, bias=False)
            nn.init.zeros_(self.headB.weight)
    def forward(self, ids, types):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(types) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for blk in self.blocks: h = blk(h, mask)
        h = self.ln(h); out = self.head(h)
        if self.use_lora: out = out + self.scale * self.headB(self.headA(h))
        return out
    def lora_params(self):
        return [p for n, p in self.named_parameters() if any(k in n for k in ("attnA", "attnB", "ffA", "ffB", "headA", "headB"))]


def load_data():
    tr = load("train"); te = load("test"); trains = {}; tests = {}
    for mode in ("image", "audio"):
        trains[mode] = [(ids, typ, lab) for ids, typ, lab in tr[mode]]
        tests[mode] = [(ids, typ, lab) for ids, typ, lab in te[mode]]
    return trains, tests


def seq_for(ids, typ): return list(ids) + [CLS], [typ] * len(ids) + [TEXT]


def make_batch(trains, n, gen, phase):
    xs, ts, ys = [], [], []
    for _ in range(n):
        mode = "image" if int(torch.randint(0, 2, (1,), generator=gen)) == 0 else "audio"
        ids, typ, lab = trains[mode][int(torch.randint(0, len(trains[mode]), (1,), generator=gen))]
        a, b = seq_for(ids, typ)
        xs.append(a); ts.append(b); ys.append(MAPS[phase][lab])
    L = max(len(x) for x in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def eval_acc(m, tests, phase):
    m.eval(); ok = n = 0
    with torch.no_grad():
        for mode in ("image", "audio"):
            for ids, typ, lab in tests[mode]:
                a, b = seq_for(ids, typ)
                x = torch.tensor([a + [252] * (16 - len(a))]); t = torch.tensor([b + [0] * (16 - len(b))])
                pred = int(m(x, t)[0, len(a) - 1, :].argmax())
                ok += int(pred == MAPS[phase][lab]); n += 1
    return ok / max(1, n)


def whash(ps):
    h = hashlib.sha256()
    for p in ps: h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:12]


def run(mode, seed):
    torch.manual_seed(seed); trains, tests = load_data()
    use_lora = mode != "full_update_replay"
    m = TinyGPT(use_lora=use_lora)
    if use_lora:
        for p in m.parameters(): p.requires_grad = False
        params = m.lora_params()
        for p in params: p.requires_grad = True
    else:
        params = list(m.parameters())
    opt = torch.optim.Adam(params, lr=0.001)
    g = torch.Generator().manual_seed(seed + 10); rg = torch.Generator().manual_seed(seed + 20)
    hashes = []
    for pi, phase in enumerate(("A", "B", "C")):
        if mode == "frozen" and pi > 0:
            pass
        else:
            for _ in range(600):
                X, T, Y, pos = make_batch(trains, 32, g, phase)
                loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
                if mode in ("lora_replay", "full_update_replay") and pi > 0:
                    for prev in ("A", "B", "C")[:pi]:
                        Xr, Tr, Yr, pr = make_batch(trains, 16, rg, prev)
                        loss = loss + F.cross_entropy(m(Xr, Tr)[torch.arange(len(Xr)), pr], Yr)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hashes.append(whash(params))
    out = {ph: round(eval_acc(m, tests, ph), 3) for ph in ("A", "B", "C")}
    return out, hashes


def main():
    res = {"note": "v35 E1 dynamic weights LoRA replay vs frozen/no_replay/full_update; all train samples, global labels; not AGI", "runs": {}}
    for mode in ("lora_replay", "lora_no_replay", "frozen", "full_update_replay"):
        rs = [run(mode, s) for s in (0, 1, 2)]
        means = {ph: round(sum(x[0][ph] for x in rs) / 3, 3) for ph in ("A", "B", "C")}
        res["runs"][mode] = {"seeds": [x[0] for x in rs], "mean": means, "hashes": [x[1] for x in rs]}
        print(mode, means, flush=True)
    fr = res["runs"]["lora_replay"]["mean"]
    passed = fr["A"] >= 0.75 and fr["B"] >= 0.75 and fr["C"] >= 0.75
    nr = res["runs"]["lora_no_replay"]["mean"]; fz = res["runs"]["frozen"]["mean"]
    passed = passed and (min(nr.values()) <= 0.50 or min(fz.values()) <= 0.50)
    res["passed_prereg"] = bool(passed)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
