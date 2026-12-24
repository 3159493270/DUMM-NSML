# -*- coding: utf-8 -*-
"""全模态大模型 + NSML 第五模态 · v2：反向传播（梯度）怎么走 —— 直接拿图回答
蓝实线=开源已有；红虚线=NSML 假设；绿虚线=反向传播（梯度）"""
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

fig, ax = plt.subplots(figsize=(20, 24), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("全模态大模型 + NSML 第五模态 · v2：反向传播（梯度）怎么走 —— 回答“NSML 会不会影响另外四个模态”",
             fontsize=14, pad=12)

box(ax, 50, 95.6, 92, 2.6,
    "五个模态共用同一套主干 W  →  反向传播必然把五个模态“捆”在一起（双向影响）",
    fs=9.0, fc="#eef7ee", ec="#0b7a0b", color="#0b5a0b", weight="bold")

# ---------- 五列模态 ----------
cols = [
    (11, "文本", "分词器\ntokenizer", "text tokens", False),
    (30, "图像", "视觉编码器\n(ViT 等) + 适配器", "image tokens", False),
    (49, "音频", "音频编码器\n+ 适配器", "audio tokens", False),
    (68, "视频", "视频编码器\n帧 + 时间位置", "video tokens", False),
    (87, "NSML 记忆\n（新模态）", "记忆编码器（新）\n记忆点/突触+出处\n→ token", "memory tokens\n[MW][MK][MV][MQ]+类型", True),
]
for xc, name, enc, tok, is_new in cols:
    ec = "#c00000" if is_new else "#222222"
    fc = "#fff4f4" if is_new else "#ffffff"
    lsy = "--" if is_new else "-"
    box(ax, xc, 91.9, 17.5, 2.4, name, fs=8.5, fc=fc, ec=ec, ls=lsy, color=ec, weight="bold")
    arrow(ax, xc, 90.6, xc, 89.8, color=ec, ls=lsy)
    box(ax, xc, 88.0, 17.5, 3.3, enc, fs=7.5, fc=fc, ec=ec, ls=lsy, color=ec if is_new else "#111111")
    arrow(ax, xc, 86.2, xc, 85.4, color=ec, ls=lsy)
    box(ax, xc, 83.8, 17.5, 2.9, tok, fs=7.5, fc=fc, ec=ec, ls=lsy, color=ec if is_new else "#111111")
    arrow(ax, xc, 82.2, xc, 80.4, color=ec, ls=lsy)

box(ax, 50, 78.9, 93, 3.0, "同一条序列 · 同词表 · 同一位置体系 · 同一套因果注意力 ｜ ids/types [B,T] → x [B,T,D]",
    fs=8.8, fc="#eef4ff", ec="#1f3b8b", color="#1f3b8b", weight="bold")
arrow(ax, 50, 77.3, 50, 73.7)

box(ax, 50, 70.0, 86, 6.8,
    "主干：Transformer × N 层（同一套 W：注意力 Q/K/V/O + FFN / MoE 专家）\n"
    "五个模态的 token 都从同一套 W 过 —— 梯度在这里混在一起",
    fs=8.2, fc="#eef4ff", ec="#1f3b8b")
arrow(ax, 50, 66.5, 50, 64.9)

box(ax, 50, 63.2, 86, 3.2, "输出头 lm_head（D×V）→ 下一个 token 的概率 → 文本 / 语音（Talker）/ 图像…",
    fs=8.2)
arrow(ax, 50, 61.5, 50, 59.7)

box(ax, 50, 57.8, 86, 3.4,
    "损失 L = 交叉熵(预测下一个 token) —— 所有位置都算：文本/图/音/视的位置，memory token 的位置也算",
    fs=8.4, fc="#f0f0f0", ec="#333333", weight="bold")

# ---------- 绿：反向传播 ----------
# loss 左边拉出来一条绿线，沿最左边往上（避开列）
ax.plot([7.2, 1.2], [57.8, 57.8], color="#0b7a0b", ls="--", lw=1.5, zorder=1)
arrow(ax, 1.2, 57.8, 1.2, 90.8, color="#0b7a0b", ls="--", lw=1.8)
ax.plot([1.2, 1.2], [90.8, 90.8], color="#0b7a0b", ls="--")
arrow(ax, 1.2, 88.0, 2.2, 88.0, color="#0b7a0b", ls="--")
arrow(ax, 1.2, 83.8, 2.2, 83.8, color="#0b7a0b", ls="--")
arrow(ax, 1.2, 78.9, 3.4, 78.9, color="#0b7a0b", ls="--")
arrow(ax, 1.2, 70.0, 6.8, 70.0, color="#0b7a0b", ls="--")
ax.text(2.4, 53.8, "反向传播（梯度）↑", fontsize=8.2, color="#0b7a0b", weight="bold")
ax.text(0.6, 66.0, "反\n向\n传\n播", fontsize=7.2, color="#0b7a0b", ha="center", va="center")

# ---------- 写回 / NSML ----------
arrow(ax, 34, 55.9, 30, 52.6, color="#c00000", ls="--")
box(ax, 26, 47.0, 44, 11.0,
    "写回（假设，未验证）\n"
    "主干 hidden → write head\n"
    "写门 gate：写不写 / 写哪条\n"
    "→ 新 memory token → 写回 NSML",
    fs=7.9, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")

box(ax, 74, 47.0, 44, 11.0,
    "NSML 记忆库（可生长）\n"
    "节点 = 记忆点（神经元）｜边 = 突触（权 w）\n"
    "有梯度的：节点向量 e_i · 边权 w_ij · 记忆编码器 E_mem\n"
    "没梯度的：节点文字、长/剪（离散）→ 靠 gate/误差/回放",
    fs=7.9, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
arrow(ax, 48.3, 47.0, 51.7, 47.0, color="#c00000", ls="--")
arrow(ax, 96.3, 49.0, 88.5, 82.2, color="#c00000", ls="--", lw=1.5, rad=-0.26)
ax.text(99.0, 66.0, "读：检索/预加载 →\n记忆编码器 → 进序列", rotation=90, fontsize=7.2, color="#c00000", ha="center", va="center")

box(ax, 50, 35.5, 90, 5.6,
    "睡眠（慢循环）：replay 旧记忆 → 固化 · 整合 · 剪枝 · 长新的（改 NSML 图 和 慢 ΔW）—— 规则由模型自己学",
    fs=8.2, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
arrow(ax, 74, 41.3, 74, 38.5, color="#c00000", ls="--")

# ---------- 回答 ----------
box(ax, 50, 24.0, 92, 12.5,
    "回答：是 —— 要有影响，而且是双向的（反向传播）\n"
    "① 共享权重通道：5 个模态的梯度都灌进同一套 W → NSML 的样本会改主干；主干又改 文/图/音/视 的表征；反过来也成立（四模态的 loss 也改 memory token 的表征）。\n"
    "② 编码器通道（解冻时）：memory token 位置的 loss 也会回传到 文/图/音/视 的编码器；四模态的 loss 也回传到记忆编码器 E_mem。\n"
    "③ 无梯度通道：节点文字、长/剪 是离散决定 → 只能靠 gate / 误差 / 回放；有梯度的是节点向量 e_i、边权 w_ij、E_mem。\n"
    "④ 唯一“不影响”的情况：编码器冻死 + NSML 只检索进 prompt —— 那就是现况（外挂），不是原生模态。",
    fs=7.9, fc="#eef7ee", ec="#0b7a0b", color="#0b4a0b")

box(ax, 50, 10.5, 92, 6.4,
    "互串的代价：记忆模态的训练会顺带改主干 → 可能跟其他四个模态打架（遗忘/干扰）\n"
    "→ 约束：每个模态的损失权重 λ、梯度隔离/投影、回放保旧　｜　要测：只加 NSML 训练，文/图/音/视 的准确率是升是降？",
    fs=7.9, fc="#fffdf2", ec="#b8860b")

box(ax, 50, 4.2, 92, 3.2,
    "图例：蓝实线 = 真实开源全模态已有 ｜ 红虚线 = NSML 第五模态（假设，未验证） ｜ 绿虚线 = 反向传播（梯度）",
    fs=7.8, fc="#ffffff", ec="#666666")

fig.tight_layout()
out = r"G:\DSH RUN\v41_nsml_min\_coop\全模态-NSML-反向传播-v2-20261221.png"
fig.savefig(out, dpi=100); plt.close(fig)
print("saved", out)
