# -*- coding: utf-8 -*-
"""图一（人话版）+ 右下留白区，供他调整"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def box(ax, cx, cy, w, h, text, fc="#ffffff", ec="#222222", fs=8.6, ls="-", lw=1.2, color="#111111", weight="normal", va="center"):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=0.5",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va=va, fontsize=fs, color=color, weight=weight, zorder=3, linespacing=1.25)

def arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.3):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1))

fig, ax = plt.subplots(figsize=(18, 21), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("图一 · 开源大模型底层计算图【人话版】  —— 上面一行=代码里的真名，下面一行=人话",
             fontsize=16, pad=10)

# ---------- 左列：流程 ----------
L = 29.5; W = 55
box(ax, L, 96.3, W, 3.2, "输入：一句话 → 每个字一个编号 [B, T]\n（例：「今天天气」→ 312, 87, 512…）", fs=8.6)
arrow(ax, L, 94.4, L, 92.7)
box(ax, L, 91.0, W, 3.3, "Embedding 查表 → 每个编号换成一串 D 个小数（向量）x [B,T,D]\n人话：一本 V 行 × D 列的字典，一个 token 就是其中一行", fs=8.4)

p = FancyBboxPatch((1.8, 36.0), 55.4, 50.5, boxstyle="round,pad=0.25,rounding_size=0.8",
                   fc="#f5f8ff", ec="#1f3b8b", lw=2.0, zorder=0)
ax.add_patch(p)
ax.text(L, 84.3, "× N 层：每一层都一模一样（7B 模型叠 32 层）", ha="center", va="center", fontsize=11, color="#1f3b8b", weight="bold")

rows = [
    (80.6, "① RMSNorm(x) → xn [B,T,D]\n人话：把数字拉回正常大小（别越乘越大）"),
    (75.9, "② q=xn·Wq，k=xn·Wk，v=xn·Wv → [B,T,H,d]（K、V 的头更少）\n人话：用三张表问“我在找谁？我是谁？我有什么？”"),
    (71.2, "③ RoPE：把 q、k 旋转一下（只乘 sin/cos，不学参数）\n人话：给每个字盖个“第几号”的章，它才分得清先后"),
    (66.5, "④ scores = q·k^T / √d → [B,H,T,T] + 因果遮罩\n人话：每个字给前面每个字打分；罩子=不许偷看后面"),
    (61.8, "⑤ attn = softmax(scores) → [B,H,T,T]\n人话：把分数变成“百分比”，加起来是 100%"),
    (57.1, "⑥ y = attn·v → 拼头 → ·Wo → y [B,T,D]；x = x + y\n人话：按百分比把前面字的信息加起来，再整理一下，加回原样"),
    (52.4, "⑦ RMSNorm(x) → xn2 [B,T,D]\n人话：再拉回正常大小一次"),
    (47.7, "⑧ FFN（SwiGLU）：h = (SiLU(xn2·Wg) ⊙ (xn2·Wu))·Wd → [B,T,D]；x = x + h\n人话：每个字单独过一遍小网络（“知识”主要存这里），再加回原样"),
    (42.4, "神经元 = 每行向量的每一格 / FF 的每一格 / 每个头\nMoE 版：FFN 换成 E 个“专家”，每个 token 选 top-k 个（DeepSeek 等）"),
]
for y, t in rows:
    box(ax, L, y, 50, 3.5, t, fs=7.8)
for a, b in [(80.6, 75.9), (75.9, 71.2), (71.2, 66.5), (66.5, 61.8), (61.8, 57.1),
             (57.1, 52.4), (52.4, 47.7), (47.7, 42.4)]:
    arrow(ax, 4.6, a - 1.75, 4.6, b + 1.75)

box(ax, L, 32.0, W, 3.4, "Final RMSNorm → lm_head（D×V，常与 Embedding 共用同一张表）→ logits [B,T,V] → softmax\n人话：把最后一层的数字翻译成“下一个字是哪个”的概率，然后挑一个", fs=7.6)
arrow(ax, L, 35.6, L, 33.8)
box(ax, L, 25.6, W, 3.0, "自回归：把挑出的字再接回输入，从头再算——一个字一个字往外蹦", fs=8.0)
arrow(ax, L, 29.9, L, 27.3)
box(ax, L, 19.6, W, 3.2, "训练时：算“预测下一个字”错了多少（交叉熵）→ 反向传播 → 改所有表里的数\n改完就冻结", fs=8.0, fc="#fff8e1", ec="#8a6d00")
box(ax, L, 13.6, W, 3.2, "推理时：表里的数一个都不动；会变的只有 KV cache\n= 这一轮看到的前文，每步多存一格", fs=8.0, fc="#fff8e1", ec="#8a6d00")
box(ax, L, 6.6, W, 3.4, "这里没有脑区、没有记忆、没有意识——只有乘加、softmax，和一次反向传播", fs=8.6, fc="#ffe8e8", ec="#a00", color="#a00", weight="bold")

# ---------- 右列：参数人话 + 空白区 ----------
ax.text(80, 97.3, "参数都放在哪（人话）", ha="center", va="center", fontsize=11, weight="bold")
rbox = [
    (93.2, "Embedding＝字典：V 行 × D 列，每个字一行数\n32000×4096 ≈ 0.13B（B=十亿个数）"),
    (86.8, "注意力四张表 Wq/Wk/Wv/Wo＝决定“看前文哪个字”\n每层 4D² ≈ 67M（M=百万个数）"),
    (80.4, "FFN 三张表 Wg/Wu/Wd＝每个字过的小网络（知识在这）\n每层 3·D·FF ≈ 135M"),
    (74.0, "× 32 层 ≈ 6.47B；lm_head ≈ 0.13B（常与字典共用）\n总共 ≈ 67 亿个数（Llama-2-7B）"),
    (67.6, "突触＝每个权重数（现在全连着，没有空的）\n神经元＝每行数字的每一格 / FF 的每一格 / 每个头"),
]
for y, t in rbox:
    box(ax, 79.5, y, 38, 4.8, t, fs=7.8, fc="#f7f7f7")

# 空白区
bx0, by0, bw, bh = 60.5, 2.0, 38.0, 58.0
pb = FancyBboxPatch((bx0, by0), bw, bh, boxstyle="round,pad=0.2,rounding_size=0.8",
                    fc="#fffdf2", ec="#b8860b", ls="--", lw=1.6, zorder=0)
ax.add_patch(pb)
ax.text(79.5, 57.6, "空白区：留给你画/写要加的东西", ha="center", va="center", fontsize=10, color="#8a6d00", weight="bold")
ax.text(79.5, 54.0, "（记忆模态区 / 生长神经元 / 连断突触 / 别的）", ha="center", va="center", fontsize=8.5, color="#8a6d00")
for gy in range(48, 6, -6):
    ax.plot([bx0 + 3, bx0 + bw - 3], [gy, gy], color="#e6d9a8", lw=0.8, ls=":", zorder=1)
    ax.plot([bx0 + 3, bx0 + bw - 3], [gy + 3, gy + 3], color="#f0e6bf", lw=0.6, ls=":", zorder=1)

fig.tight_layout()
out = r"G:\DSH RUN\v41_nsml_min\_coop\llm_底层计算图-人话版-20261221.png"
fig.savefig(out, dpi=100); plt.close(fig)
print("saved", out)
