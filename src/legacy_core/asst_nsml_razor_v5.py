# -*- coding: utf-8 -*-
"""全模态大模型 + NSML · 剃刀版 v5：闭环版
三笔：① R·Earl 闭环（写回→睡眠/回放→下一轮）② 误差来源写死 ③ 动态权重补上主干（慢 ΔW）"""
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

fig, ax = plt.subplots(figsize=(20, 26), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("全模态大模型 + NSML · 剃刀版 v5（闭环）—— R·Earl 的环闭合 · 误差写死 · 动态权重补上主干",
             fontsize=15, pad=10)
ax.text(50, 95.8, "骨架不动 + 三笔：① 写回→睡眠/回放→下一轮唤醒（闭环） ② 误差来源写死 ③ 慢 ΔW 改主干",
        ha="center", va="center", fontsize=9.2, color="#444444")

CX = 50; W = 60
# ---------- 正向 ----------
box(ax, CX, 91.5, W, 3.4, "0. 唤醒：输入提示词（用户 / 上一轮留下的条子）", fs=9.2)
arrow(ax, CX, 89.7, CX, 88.7)
box(ax, CX, 86.8, W, 3.6, "1. 模态：文本 / 图 / 音 / 视（各自编码器 → tokens）→ 同一词表", fs=9.0, fc="#eef4ff", ec="#1f3b8b")
arrow(ax, CX, 84.9, CX, 84.0)
box(ax, CX, 82.2, W, 3.4, "2. 算子①（读）：把输入变成 query → 去 NSML 记忆模态里取", fs=9.0)
arrow(ax, CX, 80.4, CX, 79.6)

box(ax, CX, 72.5, W, 14.0,
    "3. NSML 记忆模态（统一 token 场）\n"
    "· 统一 token 场：memory token 与 文 / 图 / 音 / 视 同词表、同序列、同注意力\n"
    "· 动态神经元：可长 / 可剪（由「误差 / 长期不用」触发）\n"
    "· 动态突触 = nn.Parameter（key、value 带梯度）\n"
    "· 写回 = 模型自己吐的 memory token（不是脚本抄的）",
    fs=8.2, fc="#fff4f4", ec="#c00000", ls="--", lw=1.8, color="#7a0000")
arrow(ax, CX, 65.4, CX, 64.1)

box(ax, CX, 62.0, W, 3.8, "4. 算子②（大模型）：Transformer / MoE × N（层数·宽度可扩）输入 + 记忆 一起算 → 答案 + 置信度",
    fs=8.8, fc="#eef4ff", ec="#1f3b8b")
arrow(ax, CX, 60.0, CX, 59.2)
box(ax, CX, 57.4, W, 3.2, "5. 高置信度输出（够 → 答；不够 → 不答 / 查不到）", fs=9.0, weight="bold")
arrow(ax, CX, 55.7, CX, 54.8)
box(ax, CX, 53.0, W, 3.2, "6. 输出给用户", fs=9.6, weight="bold")
arrow(ax, CX, 51.3, CX, 50.2)

# ---------- 写回 ----------
box(ax, CX, 46.5, W, 6.0,
    "7. 写回 NSML（写门 / 写头 可微，模型自己输出，不是脚本 if）\n"
    "主干 hidden → write head → 新 memory token → NSML",
    fs=8.6, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
# 写回 → NSML 的右路
ax.plot([80, 88], [46.5, 46.5], color="#c00000", ls="--", lw=1.5, zorder=1)
ax.plot([88, 88], [46.5, 72.5], color="#c00000", ls="--", lw=1.5, zorder=1)
arrow(ax, 88, 72.5, 80.2, 72.5, color="#c00000", ls="--", lw=1.5)
ax.text(89.6, 60.0, "写\n回", ha="left", va="center", fontsize=8.2, color="#c00000")

arrow(ax, CX, 43.4, CX, 39.3)
# ---------- 误差 ----------
box(ax, CX, 36.5, W, 5.2,
    "8. 误差来源（写死）：① 自监督 = 预测下一个 token（材料里自带答案）\n"
    "② 反馈 = 用户 / 现实说对错 —— 没有误差，就没有自学习",
    fs=8.4, fc="#eef7ee", ec="#0b7a0b", ls="--", color="#0b5a0b")
arrow(ax, CX, 33.8, CX, 31.5)
box(ax, CX, 29.0, W, 4.4, "9. 快循环（每步 / 每轮）：误差 → 在线改 NSML 突触  w ← w − η·∂L/∂w", fs=8.6,
    fc="#eef7ee", ec="#0b7a0b", ls="--", color="#0b5a0b")
# 快循环 → NSML 左路（x=13）
ax.plot([20, 13], [29.0, 29.0], color="#0b7a0b", ls="--", lw=1.5, zorder=1)
ax.plot([13, 13], [29.0, 72.5], color="#0b7a0b", ls="--", lw=1.5, zorder=1)
arrow(ax, 13, 72.5, 19.8, 72.5, color="#0b7a0b", ls="--", lw=1.5)
ax.text(11.4, 50.0, "改\n突\n触", ha="center", va="center", fontsize=7.6, color="#0b7a0b")

arrow(ax, CX, 26.6, CX, 24.5)
# ---------- 睡眠 ----------
box(ax, CX, 22.0, W, 4.8,
    "10. 睡眠（慢循环）：回放旧记忆 → 固化 → 慢 ΔW 改主干 W + 长 / 剪 → 下一轮",
    fs=8.6, fc="#eef7ee", ec="#0b7a0b", ls="--", color="#0b5a0b")

# 闭环：睡眠 → 回到唤醒（左路 x=8）
ax.plot([20, 8], [22.0, 22.0], color="#1f3b8b", lw=1.8, zorder=1)
ax.plot([8, 8], [22.0, 91.5], color="#1f3b8b", lw=1.8, zorder=1)
arrow(ax, 8, 91.5, 19.8, 91.5, color="#1f3b8b", lw=1.8)
ax.text(4.6, 55.0, "下\n一\n轮\n唤\n醒\n（\n闭\n环\n）", ha="center", va="center", fontsize=8.2, color="#1f3b8b")

# 底部：要验的
box(ax, CX, 9.5, 94, 6.0,
    "要验的（同参数 · 同算力 · 留出题）：\n"
    "A core 比 no_mem 强 ｜ B 去掉写门 / 快循环 / 慢循环 / 回放 → 掉 ｜ C 写错了能改 ｜ D 下一轮（闭环）真的变好",
    fs=8.2, fc="#fffdf2", ec="#b8860b")
box(ax, CX, 2.5, 94, 3.2,
    "图例：蓝/黑实线 = 已有 ｜ 红虚线 = 假设 / 未验证 ｜ 绿虚线 = 误差 / 更新（要加的）｜ 状态：目标版，Razor1 未做到",
    fs=7.8, fc="#ffffff", ec="#666666")

fig.tight_layout()
out = r"G:\DSH RUN\v41_nsml_min\_coop\全模态-NSML-剃刀版-v5-20261221.png"
fig.savefig(out, dpi=100); plt.close(fig)
print("saved", out)
