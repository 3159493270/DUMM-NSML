# -*- coding: utf-8 -*-
"""asst_dividend_probes.py — 红利探针（给小家伙摸个底，2026-12-21 02:2x）
1) 写一次、连问多次（zero-shot 多 query，模型只训练过单 query）
2) 留一模态不训（训练只用文本+图像 6 类；测试用全部 9 类含没见过的音频）
3) 注意力探针：query 最后位置是不是在看对的记忆 key
4) 记忆变大（被 MAXLEN=128 挡住：记录为未做）
输出：asst_dividend_probes_results.json
"""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import (get_protos, batch, WRITE, QUERY, MW, MK, MV, MQ, LB,
                             TEXT, IMG, AUD)

OUT = os.path.join(HERE, "asst_dividend_probes_results.json")
PAD = 252; PADT = 0

def build_base(P, mapping):
    """返回 base ids/types + 每个类的记忆块位置区间列表（在 base 序列内）"""
    ids = [WRITE]; ty = [MW]; spans = []
    for j, (p, pt) in enumerate(P):
        s = len(ids)
        ids += list(p); ty += [MK] * len(p)
        ids.append(LB + mapping[j]); ty.append(MV)
        spans.append((s, s + len(p)))
    return ids, ty, spans

def pad_collate(seqs):
    """seqs: list of (ids, ty) -> X, T padded to same length"""
    L = max(len(a) for a, _ in seqs); n = len(seqs)
    X = torch.full((n, L), PAD, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(seqs):
        X[i, :len(a)] = torch.tensor(a, dtype=torch.long); T[i, :len(b)] = torch.tensor(b, dtype=torch.long)
    return X, T

def train_standard(seed=0, steps=5000, P=None):
    torch.manual_seed(seed)
    P = P if P is not None else get_protos()
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed + 10)
    t0 = time.time()
    for _ in range(steps):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    return m, round(time.time() - t0, 1)

def acc_standard(m, P, gen, n=256, variant="full"):
    with torch.no_grad():
        X, T, Y, pos = batch(P, n, gen, variant)
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        return round(float((pred == Y).float().mean()), 3)

# ---------- Probe 1: write once, ask many ----------
def probe_multi_query(m, P, seed=123, n=128, k=3):
    """query 只选 key 长度 8 的类（text 0-2, image 3-5），保证 3 问后长度<=128"""
    gen = torch.Generator().manual_seed(seed)
    ok = [0] * k; trials = 0; over = 0
    with torch.no_grad():
        for _ in range(n):
            mapping = torch.randperm(9, generator=gen).tolist()
            cs = [int(torch.randint(0, 6, (1,), generator=gen)) for _ in range(k)]
            ids, ty, spans = build_base(P, mapping)
            res = []
            for i, c in enumerate(cs):
                key, _ = P[c]
                ids.append(QUERY); ty.append(MQ)
                ids += list(key); ty += [MQ] * len(key)
                if len(ids) > 128:
                    over += 1; res.append(False); continue
                x = torch.tensor([ids]); t = torch.tensor([ty])
                pred = int(m(x, t)[0, -1].argmax())
                res.append(pred == LB + mapping[c])
                ids.append(pred); ty.append(MV)   # 把自己的回答接回去，接着问下一句
            for i in range(min(k, len(res))):
                ok[i] += int(res[i])
            trials += 1
    return {"n": n, "k": k, "over_len": over,
            "acc_by_query": [round(o / max(trials, 1), 3) for o in ok],
            "note": "只训练过单 query；多问是零样本测试，答完把模型自己的答案接回序列"}

# ---------- Probe 2: leave-one-modality-out ----------
def probe_leave_out(seed=0, steps=5000):
    P = get_protos()
    Psub = [(p, t) for p, t in P if t in (TEXT, IMG)]  # 6 类：3 text + 3 image，无音频
    torch.manual_seed(seed)
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(steps):
        map9 = torch.randperm(9, generator=g).tolist()
        n = 32; xs, ts, ys = [], [], []
        for _ in range(n):
            c = int(torch.randint(0, len(Psub), (1,), generator=g))
            ids, ty, _ = build_base(Psub, map9[:len(Psub)])
            key, _ = Psub[c]
            ids = ids + [QUERY]; ty = ty + [MQ]
            ids = ids + list(key); ty = ty + [MQ] * len(key)
            xs.append(ids); ts.append(ty); ys.append(LB + map9[c])
        X, T = pad_collate(list(zip(xs, ts)))
        logits = m(X, T)[torch.arange(n), X.shape[1] - 1]
        loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        # 训练内 6 类 sanity（同一 6 类构造）
        X, T, Y, pos = batch(Psub, 256, tg, "full")
        acc_sub = round(float((m(X, T)[torch.arange(len(X)), pos].argmax(-1) == Y).float().mean()), 3)
        # 测试：全部 9 类（音频 3 类训练时从未出现）
        X, T, Y, pos = batch(P, 256, tg, "full")
        acc_full = round(float((m(X, T)[torch.arange(len(X)), pos].argmax(-1) == Y).float().mean()), 3)
    return {"train_classes": 6, "test_classes": 9, "chance": round(1/9, 3),
            "acc_train6": acc_sub, "acc_test9_with_unseen_audio": acc_full,
            "note": "训练只见 text+image；测试 9 类，音频 token 类型是陌生模态。chance=0.111"}

# ---------- Probe 3: attention probe ----------
def forward_attn(m, ids, types):
    B, L = ids.shape
    h = m.tok(ids) + m.typ(types) + m.pos(torch.arange(L))[None]
    mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
    attns = []
    for layer in m.layers:
        a, w = layer.self_attn(h, h, h, attn_mask=mask, need_weights=True, average_attn_weights=False)
        h = layer.norm1(h + a)
        ff = layer.linear2(layer.activation(layer.linear1(h)))
        h = layer.norm2(h + ff)
        attns.append(w[0])  # [H, L, L]
    return m.head(h), attns

def probe_attention(m, P, seed=321, n=48):
    gen = torch.Generator().manual_seed(seed)
    stats = {"correct": 0, "top1_correct": 0,
             "mass_query": [], "mass_pick": [], "mass_other": [], "mass_label": [],
             "layer0": {"pick": [], "other": []}, "layer1": {"pick": [], "other": []}}
    with torch.no_grad():
        for _ in range(n):
            mapping = torch.randperm(9, generator=gen).tolist()
            c = int(torch.randint(0, 9, (1,), generator=gen))
            base_ids, base_ty, spans = build_base(P, mapping)
            key, _ = P[c]
            ids = base_ids + [QUERY] + list(key)
            ty = base_ty + [MQ] + [MQ] * len(key)
            x = torch.tensor([ids]); t = torch.tensor([ty])
            logits, attns = forward_attn(m, x, t)
            pred = int(logits[0, -1].argmax())
            stats["correct"] += int(pred == LB + mapping[c])
            qend = len(ids)
            w1 = attns[-1].mean(0)[qend - 1, :qend]  # layer1 avg heads, last pos row
            w0 = attns[0].mean(0)[qend - 1, :qend]
            pick = spans[c]; other = [(a, b) for j, (a, b) in enumerate(spans) if j != c]
            lab_positions = [b for a, b in spans]  # label token index = end of each span (inclusive of label at b)
            # query block: from len(base_ids)+1 to end
            qblk = w1[len(base_ids) + 1: qend]
            mem_pick = float(w1[pick[0]:pick[1]].sum())
            mem_other = float(sum(w1[a:b].sum() for a, b in other))
            lab = float(sum(w1[p] for p in lab_positions if p < qend))
            stats["mass_query"].append(float(qblk.sum())); stats["mass_pick"].append(mem_pick)
            stats["mass_other"].append(mem_other); stats["mass_label"].append(lab)
            # 哪一块记忆块被看得最多？
            tops = [(float(w1[a:b].sum()), j) for j, (a, b) in enumerate(spans)]
            stats["top1_correct"] += int(max(tops)[1] == c)
            stats["layer0"]["pick"].append(float(w0[pick[0]:pick[1]].sum()))
            stats["layer0"]["other"].append(float(sum(w0[a:b].sum() for a, b in other)))
            stats["layer1"]["pick"].append(mem_pick); stats["layer1"]["other"].append(mem_other)
    avg = lambda a: round(sum(a) / max(len(a), 1), 3)
    return {"n": n, "acc": round(stats["correct"] / n, 3),
            "top1_mem_block_is_correct": round(stats["top1_correct"] / n, 3),
            "layer_last_avg_heads_share": {
                "query_block": avg(stats["mass_query"]), "correct_mem_entry": avg(stats["mass_pick"]),
                "other_8_mem_entries": avg(stats["mass_other"]), "label_tokens": avg(stats["mass_label"])},
            "layer0_pick_vs_other": {"pick": avg(stats["layer0"]["pick"]), "other": avg(stats["layer0"]["other"])},
            "layer1_pick_vs_other": {"pick": avg(stats["layer1"]["pick"]), "other": avg(stats["layer1"]["other"])},
            "note": "注意力对位置求和（layer last，头平均）；9 类记忆块，top1=对的块的比例；chance≈1/9"}

def main():
    t0 = time.time()
    print("== train full mixed model (seed 0, 5000 steps) ==", flush=True)
    m, sec = train_standard(seed=0)
    print("trained full in", sec, "s", flush=True)
    tg = torch.Generator().manual_seed(999)
    res = {"note": "dividend probes on E3 mixed toy model (UnifiedTokenGPT, 108,736 params); exploratory; not AGI",
           "model_train_s": sec}
    res["standard_full_acc"] = acc_standard(m, get_protos(), tg)
    print("std acc", res["standard_full_acc"], flush=True)

    print("== probe 1: write once, ask many ==", flush=True)
    res["p1_write_once_ask_many"] = probe_multi_query(m, get_protos())
    print(res["p1_write_once_ask_many"], flush=True)

    print("== probe 3: attention probe ==", flush=True)
    res["p3_attention"] = probe_attention(m, get_protos())
    print(json.dumps(res["p3_attention"], ensure_ascii=False), flush=True)

    print("== probe 2: leave-one-modality-out (train text+image only) ==", flush=True)
    res["p2_leave_one_out"] = probe_leave_out()
    print(res["p2_leave_one_out"], flush=True)

    res["not_done"] = {
        "p4_memory_grow": "blocked: v34 pos embedding MAXLEN=128; 18-entry memory would exceed; need L1 seq512",
        "p5_feedback_rewrite_on_E3": "not wired: E2i rewrite head is separate 6-class toy; integration is next step",
        "p7_zero_shot_composition": "not designed yet (needs new task); leave to L1",
    }
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved", OUT, flush=True)

if __name__ == "__main__":
    main()
