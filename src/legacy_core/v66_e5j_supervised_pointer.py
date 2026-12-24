# -*- coding: utf-8 -*-
"""E5j：软子串匹配 pointer + 训练期位置辅助监督（测试无位置标签）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v66_e5j_results.json")
MEM, QUERY = 75, 76; MLEN = 32; QLEN = 16; V = 128; D = 32


class SoftMatchPointer(nn.Module):
    def __init__(self):
        super().__init__(); self.E = nn.Embedding(V, D)
    def forward(self, ids):
        mem = ids[:, 1:1 + MLEN]; q = ids[:, 1 + MLEN + 1:1 + MLEN + 1 + QLEN]
        Q = F.normalize(self.E(q), dim=-1); M = F.normalize(self.E(mem), dim=-1)
        S = torch.einsum("bid,bjd->bij", Q, M)
        scores = [torch.diagonal(S[:, :, p:p + QLEN], dim1=1, dim2=2).mean(-1) for p in range(MLEN - QLEN)]
        att = torch.stack(scores, dim=1).softmax(-1)
        pos = torch.arange(QLEN, MLEN)
        oh = F.one_hot(mem[:, pos], num_classes=V).float()
        return torch.einsum("bp,bpv->bv", att, oh), att


def make_ep(arr, s, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
        p = 0
    return [MEM] + mem + [QUERY] + q, y, p


def run(seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    starts = list(range(0, split - MLEN, 8)); vstarts = list(range(split, len(arr) - MLEN, 64))
    m = SoftMatchPointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(1000):
        xs, ys, ps = [], [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y, p = make_ep(arr, s, "full", g); xs.append(a); ys.append(y); ps.append(p)
        att = m(torch.tensor(xs))[1]
        # 主损失另外算：forward 返回 logits；调用两次简单处理
        logits, att = m(torch.tensor(xs))
        loss_main = F.cross_entropy(logits, torch.tensor(ys))
        loss_aux = F.cross_entropy(torch.log(att.clamp_min(1e-8)), torch.tensor(ps))
        loss = loss_main + 0.5 * loss_aux
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0; a_acc = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y, p = make_ep(arr, s, "corrupt", tg)
            logits, att = m(torch.tensor([a])); ok += int(int(logits[0].argmax()) == int(y)); n += 1
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y, p = make_ep(arr, s, "full", tg)
            logits, att = m(torch.tensor([a]))
            ok_full = int(int(logits[0].argmax()) == int(y)); a_acc += int(int(att[0].argmax()) == int(p))
    return None


def main():
    # 重新组织：分别测 full / corrupt（训练只 full）
    out = {}
    for variant in ("full", "corrupt"):
        accs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
            starts = list(range(0, split - MLEN, 8)); vstarts = list(range(split, len(arr) - MLEN, 64))
            m = SoftMatchPointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
            for _ in range(1000):
                xs, ys, ps = [], [], []
                for _ in range(16):
                    s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
                    a, y, p = make_ep(arr, s, "full", g); xs.append(a); ys.append(y); ps.append(p)
                logits, att = m(torch.tensor(xs))
                loss = F.cross_entropy(logits, torch.tensor(ys)) + 0.5 * F.cross_entropy(torch.log(att.clamp_min(1e-8)), torch.tensor(ps))
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
            with torch.no_grad():
                for _ in range(256):
                    s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
                    a, y, p = make_ep(arr, s, variant, tg)
                    logits, att = m(torch.tensor([a])); ok += int(int(logits[0].argmax()) == int(y)); n += 1
            accs.append(round(ok / n, 3)); print(variant, seed, accs[-1], flush=True)
        out[variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
    out["passed_prereg"] = bool(out["full"]["mean"] >= 0.80 and out["corrupt"]["mean"] <= 0.30)
    out["note"] = "E5j soft-match pointer + training-only location supervision; test no position labels; not AGI"
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
