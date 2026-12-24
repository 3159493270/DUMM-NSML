# -*- coding: utf-8 -*-
"""全模态大模型 + NSML · 剃刀版 v3：只留 NSML 和 R·Earl 的最核心
照他 17:48 图那段话：
输入提示词 → 模态 → 算子 → NSML 记忆模态（统一token场，动态神经元，动态突触（参数））→ 算子 → 高置信度输出 → 反向写回到记忆模态和输出给用户"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def box(ax, cx, cy, w, h, text, fc="#ffffff", ec="#222222", fs=9.0, ls="-", lw=1.4, color="#111111", weight="normal"):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.22,rounding_size=0.6",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, zorder=3, linespacing=1.3)

def arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1))

fig, ax = plt.subplots(figsize=(18, 20), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("全模态大模型 + NSML · 剃刀版 v3 —— 只留 NSML 和 R·Earl 的最核心", fontsize=15, pad=10)
ax.text(48, 95.2, "照你 17:48 写的：输入提示词 → 模态 → 算子 → NSML 记忆模态 → 算子 → 高置信度输出 → 反向写回 + 输出给用户",
        ha="center", va="center", fontsize=9.0, color="#444444")

# ---------- 主链（正路） ----------
CX = 48; W = 48
box(ax, CX, 91.5, W, 4.0, "输入提示词", fs=10.5, weight="bold")
arrow(ax, CX, 89.4, CX, 88.2)
box(ax, CX, 85.8, W, 4.2, "模态（提示词 → token：文本 / 图 / 音 / 视 → 同一词表）", fs=9.2)
arrow(ax, CX, 83.6, CX, 81.8)
box(ax, CX, 79.4, W, 4.2, "算子 ①（读：把输入变成 query → 去记忆模态里取）", fs=9.2)
arrow(ax, CX, 77.2, CX, 70.5)

box(ax, CX, 64.0, W, 12.6,
    "NSML 记忆模态\n"
    "· 统一 token 场：memory token 与别的模态同词表、同序列、同一套注意力\n"
    "· 动态神经元：可以长 / 可以剪\n"
    "· 动态突触（参数）：可以连 / 可以断",
    fs=8.8, fc="#fff4f4", ec="#c00000", ls="--", lw=1.8, color="#7a0000", weight="normal")
arrow(ax, CX, 57.6, CX, 53.3)

box(ax, CX, 51.0, W, 4.2, "算子 ②（算：输入 + 记忆 一起算 → 答案 + 置信度）", fs=9.2)
arrow(ax, CX, 48.8, CX, 45.9)

box(ax, CX, 43.5, W, 4.4, "高置信度输出（置信度够 → 答；不够 → 不答 / 查不到）", fs=9.2, weight="bold")
arrow(ax, CX, 41.2, CX, 37.0)
box(ax, CX, 34.8, 30, 4.0, "输出给用户", fs=10, weight="bold")

# ---------- 反路：反向写回 ----------
ax.plot([32, 20.5], [41.2, 41.2], color="#c00000", lw=1.6)
ax.plot([20.5, 20.5], [41.2, 64.0], color="#c00000", lw=1.6)
arrow(ax, 20.5, 64.0, 23.7, 64.0, color="#c00000", lw=1.6)
ax.text(18.4, 53.0, "反\n向\n写\n回", ha="center", va="center", fontsize=9.5, color="#c00000", weight="bold")

# ---------- 左注：R·Earl 核心 ----------
box(ax, 9.8, 57.0, 17.5, 23.0,
    "R·Earl 的核心\n\n反向写回：\n用过的 → 写回记忆\n→ 下次能读到\n\n（唤醒/睡眠/四槽/\n预加载/出处/trust\n是外壳，不是核心）",
    fs=7.8, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")

# ---------- 右注：NSML 核心 ----------
box(ax, 88.0, 57.0, 21.0, 23.0,
    "NSML 的核心\n\n留三样：\n① 统一 token 场\n② 动态神经元\n③ 动态突触（参数）\n\n（星图/扩散/黏菌/\n检索/写门… 是外壳）",
    fs=7.8, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")

# ---------- 底：剃刀法则 ----------
box(ax, 50, 16.0, 94, 18.0,
    "剃刀法则（Occam）：这版只留核心\n"
    "留：NSML = 统一 token 场 + 动态神经元（长/剪）+ 动态突触（参数）\n"
    "      R·Earl = 反向写回（输出 → 记忆模态）\n"
    "      全模态 = 模态 → 算子 → 高置信度输出\n"
    "砍（外壳，先不画）：唤醒 · 睡眠 · 四槽 · 预加载 · 出处/trust · 星图/扩散/黏菌 · 检索 · 写门 · 岛/QQ/眼耳 · 工具 · 身体\n"
    "（它们是 R·Earl 的工程实现，不是底层架构）",
    fs=8.0, fc="#f7f7f7", ec="#555555")

fig.tight_layout()
out = r"G:\DSH RUN\v41_nsml_min\_coop\全模态-NSML-剃刀版-v3-20261221.png"
fig.savefig(out, dpi=100); plt.close(fig)
print("saved", out)
