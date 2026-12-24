# -*- coding: utf-8 -*-
"""全模态大模型架构 + NSML 记忆模态（第五模态）
蓝实线=真实开源全模态模型已有的；红虚线=我们加的新模态（假设，未验证）"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def box(ax, cx, cy, w, h, text, fc="#ffffff", ec="#222222", fs=8.0, ls="-", lw=1.3, color="#111111", weight="normal"):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.22,rounding_size=0.5",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, zorder=3, linespacing=1.25)

def arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.3, rad=None):
    kw = dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1)
    if rad is not None:
        kw["connectionstyle"] = f"arc3,rad={rad}"
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1, arrowprops=kw)

fig, ax = plt.subplots(figsize=(20, 22), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("全模态大模型架构 + NSML 作为第五模态（记忆模态）—— 蓝实线=开源已有的；红虚线=我们加的（假设，未验证）",
             fontsize=14.5, pad=12)

# ---------- ① 五个模态列 ----------
ax.text(50, 95.8, "① 五路模态 → 各自 token 化 → 同一条序列  ｜ 真实开源全模态 = 编码器 + 适配器，不是砍掉编码器",
        ha="center", va="center", fontsize=10.5, weight="bold", color="#1f3b8b")

cols = [
    (11, "文本", "分词器\ntokenizer", "text tokens", False),
    (30, "图像", "视觉编码器\n(ViT 等) + 适配器", "image tokens", False),
    (49, "音频", "音频编码器\n+ 适配器", "audio tokens", False),
    (68, "视频", "视频编码器\n帧 + 时间位置", "video tokens", False),
    (86, "NSML 记忆\n（新模态）", "记忆编码器（新）\n记忆点/突触 + 出处\n→ token", "memory tokens\n[MW][MK][MV][MQ] + 类型", True),
]
for xc, name, enc, tok, is_new in cols:
    ec = "#c00000" if is_new else "#222222"
    fc = "#fff4f4" if is_new else "#ffffff"
    lsy = "--" if is_new else "-"
    box(ax, xc, 92.5, 17.5, 2.6, name, fs=8.6, fc=fc, ec=ec, ls=lsy, color=ec, weight="bold")
    arrow(ax, xc, 91.1, xc, 90.1, color=ec, ls=lsy)
    box(ax, xc, 88.2, 17.5, 3.4, enc, fs=7.6, fc=fc, ec=ec, ls=lsy, color=ec if is_new else "#111111")
    arrow(ax, xc, 86.4, xc, 85.4, color=ec, ls=lsy)
    box(ax, xc, 83.7, 17.5, 3.0, tok, fs=7.6, fc=fc, ec=ec, ls=lsy, color=ec if is_new else "#111111")
    arrow(ax, xc, 82.1, xc, 80.1, color=ec, ls=lsy)

# 统一序列
box(ax, 50, 78.3, 93, 3.2, "同一条序列 · 同词表 · 同一位置体系 · 同一套因果注意力 ｜ ids/types [B,T] → x [B,T,D]",
    fs=9.0, fc="#eef4ff", ec="#1f3b8b", color="#1f3b8b", weight="bold")
arrow(ax, 50, 76.6, 50, 72.7)

# 主干
box(ax, 50, 68.0, 86, 8.8,
    "主干：Transformer × N 层（每层：注意力 → 残差；FFN / MoE 专家 → 残差）\n"
    "注意力：Q/K/V → q·k^T/√d → 因果 mask → softmax → ×V → 输出投影\n"
    "FFN：SwiGLU（或 MoE：E 个专家 + router 选 top-k）\n"
    "所有模态共用同一套权重、同一套注意力 —— 不设模态专属 adapter 进主干",
    fs=7.8, fc="#eef4ff", ec="#1f3b8b")
arrow(ax, 50, 63.5, 50, 60.6)

# 输出
box(ax, 50, 58.0, 86, 4.8,
    "输出头 lm_head（D×V）→ 下一个 token 的概率 → 文本 / 语音（Talker）/ 图像…\n"
    "自回归：输出接回输入，逐 token 生成",
    fs=8.2)

# ---------- ② 写回 & NSML 库 ----------
arrow(ax, 34, 55.5, 30, 50.5, color="#c00000", ls="--")
box(ax, 26, 43.5, 44, 12.5,
    "写回（目标，未验证）\n"
    "主干 hidden → write head\n"
    "写门 gate：写不写 / 写哪条\n"
    "→ 新 memory token → 新记忆点 / 新突触\n"
    "（带出处、trust）→ 写回 NSML",
    fs=7.9, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")

box(ax, 74, 43.5, 44, 12.5,
    "NSML 记忆库（可生长）\n"
    "节点 = 记忆点（神经元）：一句带出处的话\n"
    "边 = 突触（权 w）：记忆点之间的关系\n"
    "长：新节点 / 新边 ｜ 剪：不用 / 低可信 / 错\n"
    "（封藏可撤）｜ 出处 / trust 跟着走",
    fs=7.9, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
arrow(ax, 48.3, 43.5, 51.7, 43.5, color="#c00000", ls="--")

# 读取回流（右侧弧线：NSML → 记忆编码器列）
arrow(ax, 96.3, 45.5, 88.5, 82.0, color="#c00000", ls="--", lw=1.5, rad=-0.28)
ax.text(99.0, 64.0, "读：检索/预加载 →\n记忆编码器 → 进序列", rotation=90, fontsize=7.4, color="#c00000", ha="center", va="center")

# 睡眠慢循环
box(ax, 50, 29.5, 90, 7.2,
    "睡眠（慢循环）：replay 旧记忆 → 固化 · 整合 · 剪枝 · 长新的（改 NSML 的图 和 慢 ΔW）\n"
    "—— 规则由模型自己学（写门 + 回放），不是脚本按步数长",
    fs=8.2, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
arrow(ax, 74, 37.2, 74, 33.3, color="#c00000", ls="--")

# ---------- ③ 注释与图例 ----------
box(ax, 50, 18.0, 92, 8.0,
    "真实开源全模态的路子（不是编的）：Qwen3-Omni（Thinker+Talker 两个 MoE，含视觉/音频编码器）｜ InternVL3（ViT+MLP+LLM，Native 多模态预训练）｜ "
    "DeepSeek-VL2（SigLIP+MLP 适配+MoE）\n"
    "“原生” = 预训练阶段就把多模态混着训 + 统一位置编码/特征注入，不是砍掉编码器。→ NSML 也照这个来：一个记忆编码器 → memory token → 同一序列。\n"
    "NSML 这个模态特殊在哪：别的模态只有“读入”；它还有“写出”（write head → 写回 NSML）和“长/剪”（结构可塑性）。",
    fs=7.7, fc="#f7f7f7", ec="#555555")

box(ax, 50, 7.5, 92, 4.8,
    "图例：蓝实线 = 真实开源全模态模型里已经有的 ｜ 红虚线 = 我们加的（NSML 作为第五模态）= 假设，未验证\n"
    "要测：同参数量 · 同算力 · 留出题下，有 NSML 模态 vs 没有，谁强？去掉记忆模态掉多少？",
    fs=7.8, fc="#ffffff", ec="#666666")

fig.tight_layout()
out = r"G:\DSH RUN\v41_nsml_min\_coop\全模态大模型-加NSML模态-20261221.png"
fig.savefig(out, dpi=100); plt.close(fig)
print("saved", out)
