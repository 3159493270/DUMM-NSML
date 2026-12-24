# -*- coding: utf-8 -*-
"""全模态大模型 + NSML · 剃刀版 v4：给「写回」和「突触」装上发动机
改法①：写门/写头是模型的一部分（可微，由反向传播学）
改法②：突触是参数（nn.Parameter），误差在线改；长/剪由误差/长期不用触发"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def box(ax, cx, cy, w, h, text, fc="#ffffff", ec="#222222", fs=8.6, ls="-", lw=1.4, color="#111111", weight="normal"):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.22,rounding_size=0.6",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, zorder=3, linespacing=1.3)

def arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1))

fig, ax = plt.subplots(figsize=(20, 24), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("全模态大模型 + NSML · 剃刀版 v4 —— 给「写回」和「突触」装上发动机", fontsize=15, pad=10)
ax.text(50, 95.6, "照你 17:48 那条链；v3 只是骨架，v4 把两处空转补成真的：写门可微 · 突触是参数 · 误差在线改",
        ha="center", va="center", fontsize=9.0, color="#444444")

CX = 42; W = 46
box(ax, CX, 91.5, W, 3.4, "输入提示词", fs=10.5, weight="bold")
arrow(ax, CX, 89.7, CX, 88.1)
box(ax, CX, 86.2, W, 3.4, "模态（提示词 → token：文本 / 图 / 音 / 视 → 同一词表）", fs=9.0)
arrow(ax, CX, 84.4, CX, 83.0)
box(ax, CX, 81.0, W, 3.4, "算子 ①（读：把输入变成 query → 去记忆模态里取）", fs=9.0)
arrow(ax, CX, 79.2, CX, 76.6)

box(ax, CX, 69.0, W, 14.2,
    "NSML 记忆模态\n"
    "· 统一 token 场：memory token 与别的模态同词表、同序列、同一套注意力\n"
    "· 动态神经元：可长 / 可剪（由「误差 / 长期不用」触发）\n"
    "· 动态突触 = 参数 nn.Parameter（key、value 都带梯度）\n"
    "· 写回 = 新 memory token（模型自己吐的，不是脚本抄的）",
    fs=8.2, fc="#fff4f4", ec="#c00000", ls="--", lw=1.8, color="#7a0000")
arrow(ax, CX, 61.8, CX, 57.6)

box(ax, CX, 55.5, W, 3.6, "算子 ②（算：输入 + 记忆 一起算 → 答案 + 置信度）", fs=9.0)
arrow(ax, CX, 53.6, CX, 51.2)
box(ax, CX, 48.9, W, 3.8, "高置信度输出（置信度够 → 答；不够 → 不答 / 查不到）", fs=9.0, weight="bold")
arrow(ax, CX, 46.9, CX, 44.0)
box(ax, CX, 42.0, 34, 3.4, "输出给用户", fs=10, weight="bold")

# ---------- 右栏：改法① 写门 ----------
RX = 84.0
box(ax, RX, 70.5, 29, 13.5,
    "写门 / 写头（改法①，可微）\n"
    "算子② hidden → write head\n"
    "写门 gate = 模型自己输出的概率（学出来）\n"
    "写不写 / 写哪条 = 模型输出\n"
    "→ 新 memory token → 写回 NSML",
    fs=7.7, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
arrow(ax, 65.3, 56.6, 69.4, 66.8, color="#c00000", ls="--")
arrow(ax, 69.4, 70.5, 65.4, 70.5, color="#c00000", ls="--")

# ---------- 右栏：改法② 学习信号（误差） ----------
box(ax, RX, 49.5, 29, 13.5,
    "学习信号（改法②，误差）\n"
    "误差 = 预测 vs 真值 / 下一 token 的 surprise\n"
    "误差 → 在线改突触：w ← w − η·∂L/∂w\n"
    "一步就改，不等 1000 步脚本训练\n"
    "写错能改：不会刻死",
    fs=7.7, fc="#eef7ee", ec="#0b7a0b", ls="--", color="#0b5a0b")
arrow(ax, 65.4, 48.9, 69.4, 48.9, color="#0b7a0b", ls="--")
# 误差 → NSML 突触：走一条折线
ax.plot([84, 84], [56.3, 59.4], color="#0b7a0b", ls="--", lw=1.5, zorder=1)
ax.plot([84, 42], [59.4, 59.4], color="#0b7a0b", ls="--", lw=1.5, zorder=1)
arrow(ax, 42, 59.4, 42, 61.6, color="#0b7a0b", ls="--", lw=1.5)

# ---------- 判词 ----------
box(ax, 50, 24.0, 96, 21.0,
    "判词：Razor1 现在这版，还不算「动态权重 / 自学习」—— 四处空转\n"
    "  ① 写回是脚本 if（置信度 ≥ .90），不是模型学出来的写门\n"
    "  ② key/value 是 buffer 里的查表条目（无梯度），不是参数\n"
    "  ③ 基座算子还在用 Adam 1000 步脚本训练\n"
    "  ④ no_mem 也 .97–1.0 → 记忆没被证明有用\n"
    "v4 要验（同参数 · 同算力 · 留出题）：\n"
    "  A core 必须拉开 no_mem ｜ B 去掉写门就掉 ｜ C 去掉突触更新就掉 ｜ D 写错了能改",
    fs=8.4, fc="#fffdf2", ec="#b8860b")

box(ax, 50, 8.0, 96, 3.6,
    "图例：红虚线 = 假设 / 未验证 ｜ 绿虚线 = 误差更新（要加的） ｜ 蓝/黑实线 = 已有",
    fs=7.9, fc="#ffffff", ec="#666666")

fig.tight_layout()
out = r"G:\DSH RUN\v41_nsml_min\_coop\全模态-NSML-剃刀版-v4-20261221.png"
fig.savefig(out, dpi=100); plt.close(fig)
print("saved", out)
