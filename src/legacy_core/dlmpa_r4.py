# -*- coding: utf-8 -*-
"""DLMPA-R4: strong-baseline comparison in R2b/R3 readout-phase setup.
Variants: full (slow delta+replay), lora_all (generic LoRA all linear+replay),
all_update (all params+replay), frozen, oracle_rag (exact lookup upper bound).
Pre-registered: DLMPA-R4-预注册-20261221.md. Toy; not full architecture proof."""
import json, math, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min2 as M
import dlmpa_r2b as R2B

OUT = os.path.join(HERE, "dlmpa_r4_results.json")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["full", "lora_all", "all_update", "frozen", "oracle_rag"]
STEPS, BATCH, LR = 150, 16, 1e-3
V, D, HEADS, FF, RANK = M.V, M.D, M.HEADS, M.FF, M.RANK


class LoRALinear(nn.Module):
    def __init__(self, base, r=RANK):
        super().__init__(); self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + (x @ self.A.t()) @ self.B.t()


class LoRABlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D); self.qkv = nn.Linear(D, 3 * D); self.out = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D); self.w1 = nn.Linear(D, FF); self.w2 = nn.Linear(FF, D); self.act = nn.GELU()
        self.lora_qkv = LoRALinear(self.qkv); self.lora_out = LoRALinear(self.out)
        self.lora_w1 = LoRALinear(self.w1); self.lora_w2 = LoRALinear(self.w2)
    def forward(self, h):
        B, T, _ = h.shape; dh = D // HEADS
        x = self.ln1(h)
        q, k, v = self.lora_qkv(x).chunk(3, -1)
        q = q.view(B, T, HEADS, dh).transpose(1, 2); k = k.view(B, T, HEADS, dh).transpose(1, 2); v = v.view(B, T, HEADS, dh).transpose(1, 2)
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device="cpu"), diagonal=1).to(h.device)
        att = torch.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(dh)).masked_fill(mask, -1e9), -1)
        h = h + self.lora_out((att @ v).transpose(1, 2).reshape(B, T, D))
        x = self.ln2(h)
        h = h + (self.w2(self.act(self.lora_w1(x))) + self.lora_w2(self.act(self.lora_w1(x))))
        return h


class LoRAModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(M.MAXLEN, D)
        self.blocks = nn.ModuleList([LoRABlock() for _ in range(M.LAYERS)])
        self.head = nn.Linear(D, V); self.head_lora = LoRALinear(self.head)
    def forward(self, ids):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for b in self.blocks: h = b(h)
        mask = (ids != M.PAD); last = mask.float().cumsum(1).argmax(1)
        return self.head_lora(h[torch.arange(h.shape[0], device=h.device), last])


def concat_batches(Xc, Yc, Xo, Yo, device):
    L = max(Xc.shape[1], Xo.shape[1])
    if Xc.shape[1] < L: Xc = F.pad(Xc, (0, L - Xc.shape[1]), value=M.PAD)
    if Xo.shape[1] < L: Xo = F.pad(Xo, (0, L - Xo.shape[1]), value=M.PAD)
    return torch.cat([Xc, Xo], 0).to(device), torch.cat([Yc, Yo], 0).to(device)


def train_model(variant, seed, device):
    torch.manual_seed(seed)
    if variant == "lora_all":
        model = LoRAModel().to(device)
        for p in model.parameters(): p.requires_grad = False
        for n, p in model.named_parameters():
            # 只解冻 LoRA 的 A/B；不能按 "lora_" 前缀解冻（会把 base 权重一起放开）
            if n.endswith(".A") or n.endswith(".B"): p.requires_grad = True
    elif variant == "all_update":
        model = M.DLMPA2Model().to(device)
        for p in model.parameters(): p.requires_grad = True
    elif variant in ("full", "frozen"):
        model = M.DLMPA2Model().to(device); M.freeze_base(model)
    else:  # oracle
        return None, None
    if variant == "frozen":
        maps = [torch.randperm(4, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
        return model, maps
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    g = torch.Generator().manual_seed(seed + 7)
    maps = [torch.randperm(4, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    for pi, (pid, mapping) in enumerate(zip(M.PHASES, maps)):
        model.train()
        for step in range(STEPS):
            if pi > 0:
                Xc, Yc = R2B.make_batch([mapping], [pid], BATCH // 2, g)
                old = torch.randint(0, pi, (1,), generator=g).item()
                Xo, Yo = R2B.make_batch([maps[old]], [M.PHASES[old]], BATCH // 2, g)
                X, Y = concat_batches(Xc, Yc, Xo, Yo, device)
            else:
                X, Y = R2B.make_batch([mapping], [pid], BATCH, g); X = X.to(device); Y = Y.to(device)
            loss = F.cross_entropy(model(X), Y)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model, maps


def run(variant, seed, device):
    torch.manual_seed(seed)
    model, maps = train_model(variant, seed, device)
    if variant == "oracle_rag":
        # exact table lookup of (phase, key)->label, no learning
        return {"variant": variant, "seed": seed, "final_ABC": [1.0, 1.0, 1.0],
                "mean_ABC": 1.0, "trainable_params": 0, "note": "oracle exact lookup, non-learned upper bound"}
    accs = [R2B.eval_with_token(model, M.PHASES[j], maps[j], device) for j in range(3)]
    return {"variant": variant, "seed": seed, "maps": maps, "final_ABC": accs,
            "mean_ABC": round(sum(accs) / 3, 4),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-R4 strong baselines in R2b/R3 setup; toy; not architecture proof",
           "pre_registration": "DLMPA-R4-预注册-20261221.md", "device": str(device),
           "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = run(v, s, device); res["runs"][v].append(r)
            print("DONE", v, s, {"ABC": r["final_ABC"], "mean_ABC": r["mean_ABC"], "trainable": r.get("trainable_params")}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        means = {v: res["runs"][v][i]["mean_ABC"] for v in VARIANTS}
        adv_lora = round(means["full"] - means["lora_all"], 4)
        adv_all = round(means["full"] - means["all_update"], 4)
        rows.append({"seed": s, "mean_ABC": means, "full_minus_lora": adv_lora,
                     "full_minus_all_update": adv_all,
                     "no_arch_advantage": bool(adv_lora < .05 or adv_all < .05)})
    res["gate_rows"] = rows
    res["no_arch_advantage_any_seed"] = bool(any(r["no_arch_advantage"] for r in rows))
    res["passed_prereg"] = bool(not res["no_arch_advantage_any_seed"])
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "no_arch_advantage": res["no_arch_advantage_any_seed"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
