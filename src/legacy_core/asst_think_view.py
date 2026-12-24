# -*- coding: utf-8 -*-
"""asst_think_view.py — 给小家伙开“想法窗”：注意力热图 + 逐 token 预测分布
不是 CoT（它不会心里说话），是：
  ① 每个 token 预测时 top-5 候选 + 概率（它“在犹豫什么”）；
  ② 最后一层（头平均）注意力矩阵 + 预测位对各 token 的注意力份额（它“在看哪”）；
  ③ 每层注意力（只看预测位那一行）汇总，看“从哪一层开始看对地方”。
模型：L0_all (SchoolGPT 129,734) / CatGPT (136,072) / L1MM (SchoolL1GPT 6.96M, v24 协议 seed 20261221) / E3o (UnifiedTokenGPT 108,736)
输出：asst_think_<case>.png + asst_think_view_results.json
"""
import json, os, sys
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

def load_torch(p):
    return torch.load(p, map_location="cpu", weights_only=False)

def forward_attn(m, ids, kind, types=None):
    B, L = ids.shape
    if types is not None:
        h = m.tok(ids) + m.typ(types) + m.pos(torch.arange(L))[None]
    elif kind == "l0":
        h = m.tok(ids) + m.typ(torch.ones_like(ids)) + m.pos(torch.arange(L))[None]
    else:
        h = m.tok(ids) + m.pos(torch.arange(L))[None]
    mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
    attns = []
    for layer in m.layers:
        a, w = layer.self_attn(h, h, h, attn_mask=mask, need_weights=True, average_attn_weights=False)
        h = layer.norm1(h + a)
        ff = layer.linear2(layer.activation(layer.linear1(h)))
        h = layer.norm2(h + ff)
        attns.append(w[0].detach().clone())   # [H, L, L]
    return m.head(h)[0].detach(), attns

def summarize(logits_row, inv, k=5):
    p = F.softmax(logits_row, dim=-1)
    top = p.topk(k)
    return [{"tok": inv.get(int(i), str(int(i))), "id": int(i), "p": round(float(v), 4)}
            for v, i in zip(top.values, top.indices)]

def case_view(name, m, ids, kind, inv, labels, out_json, dpi=110, note="", types=None):
    with torch.no_grad():
        t = torch.tensor([types]) if types is not None else None
        logits, attns = forward_attn(m, torch.tensor([ids]), kind, t)
    L = len(ids)
    top5 = summarize(logits[-1], inv)
    # 每层，预测位（最后一个 token）那一行，头平均
    layers_rows = [a.mean(0)[-1, :L].numpy() for a in attns]
    last = layers_rows[-1]
    order = np.argsort(-last)[:10]
    top_att = [{"pos": int(i), "tok": labels[i], "w": round(float(last[i]), 4)} for i in order]
    prompt_positions = [i for i in range(L - 1)]  # 除预测位本身
    mass = {
        "last_layer_avg_heads_on_prompt": round(float(last[:-1].sum()), 3),
        "last_layer_avg_heads_on_self": round(float(last[-1]), 3),
        "per_layer_mass_on_prompt": [round(float(r[:-1].sum()), 3) for r in layers_rows],
    }
    res = {"case": name, "note": note, "len": L, "top5_next": top5,
           "top10_attended_from_predict_pos": top_att, "mass": mass,
           "prompt_tokens": labels[:-1], "predict_pos_token": labels[-1]}
    # --- 画图 ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    A = attns[-1].mean(0)[:L, :L].numpy()
    im = axes[0].imshow(A, cmap="viridis", vmin=0, vmax=max(1e-6, float(A.max())))
    axes[0].set_title(f"{name}: last-layer attention (head-avg), L={L}")
    axes[0].set_xlabel("attended token pos"); axes[0].set_ylabel("query pos")
    if L <= 24:
        axes[0].set_xticks(range(L)); axes[0].set_xticklabels(labels, rotation=60, fontsize=6)
        axes[0].set_yticks(range(L)); axes[0].set_yticklabels(labels, fontsize=6)
    fig.colorbar(im, ax=axes[0], fraction=0.045)
    xs = np.arange(L)
    axes[1].bar(xs, last, color="steelblue")
    axes[1].set_title(f"{name}: attention from predict-pos (layer last)")
    axes[1].set_xlabel("token pos"); axes[1].set_ylabel("weight")
    if L <= 24:
        axes[1].set_xticks(xs); axes[1].set_xticklabels(labels, rotation=60, fontsize=6)
    fig.suptitle(f"{name} | top5 next: " + ", ".join(f"{t['tok']}={t['p']}" for t in top5), fontsize=9)
    fig.tight_layout()
    out_png = os.path.join(HERE, f"asst_think_{name}.png")
    fig.savefig(out_png, dpi=dpi); plt.close(fig)
    res["png"] = out_png
    out_json[name] = res
    print("===", name, "L", L, "| top5", [(t["tok"], t["p"]) for t in top5])
    print("   attn prompt mass per layer", mass["per_layer_mass_on_prompt"], "| last:", mass["last_layer_avg_heads_on_prompt"])
    print("   top attended:", top_att[:6], flush=True)
    return res

def l0_cases(out):
    from asst_school_L0_all import SchoolGPT, load_entries
    ck = load_torch(os.path.join(HERE, "asst_school_L0_all_weights.pt"))
    vocab = ck["vocab"]; inv = {v: k for k, v in vocab.items()}
    m = SchoolGPT(ck["V"]); m.load_state_dict(ck["state_dict"]); m.eval()
    def ids_for(prompt):
        return [1] + [vocab[c] for c in prompt if c in vocab] + [3]
    for name, p in [("L0_画太阳", "画太阳"), ("L0_鱼念是谁", "鱼念是谁？"), ("L0_介绍自己", "介绍一下你自己")]:
        ids = ids_for(p)
        labels = [inv.get(i, "?") for i in ids]
        case_view(name, m, ids, "l0", inv, labels, out, note="L0_all 129,734；首答位（prompt+SEP 后）")

def cat_case(out):
    from asst_cat_draw import CatGPT
    ck = load_torch(os.path.join(HERE, "asst_cat_draw_weights.pt"))
    vocab = ck["vocab"]; inv = {v: k for k, v in vocab.items()}
    m = CatGPT(ck["V"]); m.load_state_dict(ck["state_dict"]); m.eval()
    ids = [1] + [vocab[c] for c in "画猫"] + [3]
    labels = [inv.get(i, "?") for i in ids]
    case_view("cat_画猫", m, ids, "cat", inv, labels, out, note="CatGPT 136,072；首答位（首 bit）")

def l1mm_cases(out):
    from asst_school_L1 import SchoolL1GPT
    from asst_school_L1mm import IMG, MUS, VID
    from asst_school_L1mm_v6 import VALS8
    ck = load_torch(os.path.join(HERE, "asst_probe2_L1mm_weights.pt"))
    vocab = ck["vocab"]; inv = {v: k for k, v in vocab.items()}
    m = SchoolL1GPT(ck["V"]); m.load_state_dict(ck["state_dict"]); m.eval()
    EXT = os.path.join(ROOT, "教材", "扩展", "v11")
    tags = {"music": MUS, "image": IMG, "video": VID}
    for mod in ["music", "image", "video"]:
        cards = json.load(open(os.path.join(EXT, f"{mod}_cards.json"), encoding="utf-8"))["cards"]
        dev = [c for c in cards if c["split"] == "dev"]
        c = dev[0] if dev else cards[0]
        toks = [VALS8[int(v) % 8] for v in c["tokens"]]
        ids = [1, tags[mod]] + toks + [3]
        labels = ["BOS", f"<{mod}>"] + [f"t{i}" for i in range(len(toks))] + ["SEP"]
        case_view(f"L1MM_{mod}", m, ids, "l1mm", inv, labels, out,
                  note=f"L1MM 6.96M；dev 卡 {c['id']}，标题“{c.get('title')}”；首字位")

def e3_case(out):
    from v34_minimal_unified_prototype import UnifiedTokenGPT
    from v51_e3l_mixed12 import get_protos, batch, WRITE, QUERY, MW, MK, MV, MQ, LB
    ck = load_torch(os.path.join(HERE, "asst_e3o_weights_seed3.pt"))
    m = UnifiedTokenGPT(); m.load_state_dict(ck["state_dict"]); m.eval()
    P = get_protos()
    g = torch.Generator().manual_seed(123)
    mapping = torch.randperm(9, generator=g).tolist()
    c = int(torch.randint(0, 9, (1,), generator=g))
    ids = [WRITE]; ty = [MW]; spans = []
    for j, (p, pt) in enumerate(P):
        s = len(ids); ids += list(p); ty += [MK] * len(p)
        ids.append(LB + mapping[j]); ty.append(MV); spans.append((s, s + len(p), len(p)))
    key, _ = P[c]
    qstart = len(ids) + 1
    ids += [QUERY] + list(key); ty += [MQ] * (1 + len(key))
    L = len(ids)
    labels = []
    for i in range(L):
        if i == 0: labels.append("WRITE")
        elif i == qstart - 1: labels.append("QUERY")
        elif i >= qstart: labels.append("qkey")
        else: labels.append("mem")
    inv = {LB + j: f"L{j}" for j in range(9)}
    case_view("E3o_question", m, ids, "e3", inv, labels, out, types=ty,
              note=f"E3o 108,736 seed3；映射 {mapping}；问第 {c} 类（真 label=L{mapping[c]}）")
    # 各类 token 的注意力质量（记忆块 / query 块 / 标签位）
    res = out["E3o_question"]
    print("E3 spans:", spans, "qstart", qstart, "c", c)

def main():
    out = {}
    l0_cases(out)
    cat_case(out)
    l1mm_cases(out)
    try:
        e3_case(out)
    except Exception as ex:
        print("E3 case failed:", repr(ex)[:200])
    json.dump(out, open(os.path.join(HERE, "asst_think_view_results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved asst_think_view_results.json")

if __name__ == "__main__":
    main()
