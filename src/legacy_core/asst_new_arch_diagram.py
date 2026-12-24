# -*- coding: utf-8 -*-
"""全新架构图（脑区版）：R·Earl 环为骨架；NSML=海马体记忆脑区（可生长图）；大模型=皮层脑区
蓝实线=在跑；红虚线=目标/假设（未验证）"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def box(ax, cx, cy, w, h, text, fc="#ffffff", ec="#222222", fs=8.2, ls="-", lw=1.3, color="#111111", weight="normal"):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=0.6",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, zorder=3, linespacing=1.3)

def arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.4):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=2, shrinkB=2))

fig, ax = plt.subplots(figsize=(18, 21), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("全新架构图 v0（脑区版）—— R·Earl 环为骨架 ｜ 蓝实线=在跑 ｜ 红虚线=目标/假设（未验证）",
             fontsize=15, pad=10)

# ============ 左：R·Earl 环 ============
ax.text(29, 95.0, "① 环：R·Earl 每一轮怎么转（已在跑）", ha="center", va="center", fontsize=11, weight="bold", color="#1f3b8b")
steps = [
    (90.3, "1. 唤醒：他唤醒 / 自唤醒\n（R·Earl 调度核：计划任务 · 群信 · 岛 · 心跳）"),
    (84.7, "2. 四槽上行 = 意识（本轮工作上下文）\n[0]人格核心 ｜ [1]当轮上下文 ｜ [2]输入或睡前条子 ｜ [3]预加载检索来的记忆点"),
    (79.1, "3. 大脑皮层（大模型脑区）\n生成 · 思维链（持续运算放电）· 调用工具"),
    (73.5, "4. 记忆涌现（输出）\n岛 / QQ / 语音 / 图 / 文件 / 工具结果"),
    (67.9, "5. 落回海马体（写回，带出处）\n记忆点 + 突触（谁说的、何时、可信度）"),
    (62.3, "6. 睡前条子 / 任务单 → 睡眠\n清洗 · 整理 · 归档 · 预加载 · 预缓存"),
]
for y, t in steps:
    box(ax, 29.5, y, 55, 3.9, t, fs=8.0)
for a, b in [(90.3, 84.7), (84.7, 79.1), (79.1, 73.5), (73.5, 67.9), (67.9, 62.3)]:
    arrow(ax, 29.5, a - 1.95, 29.5, b + 1.95)
# 回到 1 的大回环（左侧）
ax.plot([1.6, 1.6], [62.3, 90.3], color="#1f3b8b", lw=1.5, zorder=1)
arrow(ax, 1.6, 90.3, 1.6, 92.6, color="#1f3b8b", lw=1.5)
ax.plot([1.6, 1.5], [90.3, 90.3], color="#1f3b8b", lw=1.5)
ax.text(1.0, 76.5, "下\n一\n轮", ha="center", va="center", fontsize=8, color="#1f3b8b")

# 脑区标注（右缘小标签）
for yy, lab in [(84.7, "海马体"), (79.1, "皮层"), (67.9, "海马体")]:
    box(ax, 56.3, yy, 6.5, 2.4, lab, fs=7.0, fc="#eef4ff", ec="#1f3b8b", color="#1f3b8b")

# 左下列表：脑区是什么
box(ax, 29.5, 43.5, 55, 20.0,
    "【R·Earl 的“脑区”（功能分区，不是解剖学）】\n"
    "额叶海马体 = NSML 记忆库 + 四槽预加载        ｜ 现在：在跑（记忆在模型外面）\n"
    "大脑皮层   = 大模型（DeepSeek 云脑 / 本地样机）｜ 现在：在跑（API / 本机）\n"
    "调度核     = R·Earl 环（何时醒 / 何时写 / 何时睡）｜ 现在：在跑\n"
    "意识       = 四槽 / 本轮上下文               ｜ 现在：在跑\n"
    "身体与工具 = 岛 · QQ · 眼睛耳朵嘴 · 工具库 · IO 总线 ｜ 现在：在跑",
    fs=7.9, fc="#f7f9ff", ec="#1f3b8b")

box(ax, 29.5, 20.5, 55, 12.0,
    "【目标（红虚线，未验证）：让 NSML 从“外挂库”变成“原生记忆模态”】\n"
    "· NSML 的节点=记忆点（神经元）、边=突触 —— 可长、可断\n"
    "· 对模型来说，它就是同词表、同序列、同一套注意力里的 memory token\n"
    "· 模型自己决定写什么（write gate），自己长、自己剪；睡时回放固化\n"
    "· 不是把 NSML 塞进 prompt —— 是让它变成模型的一类 token（第五模态）",
    fs=7.9, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")

# ============ 右：NSML 脑区放大 + 接口 ============
ax.text(79, 95.0, "② 两个脑区放大 + 接口", ha="center", va="center", fontsize=11, weight="bold", color="#1f3b8b")

box(ax, 79, 80.5, 38, 22.5,
    "【NSML 海马体记忆脑区】可生长的图\n"
    "节点 = 记忆点（神经元）：一句带出处的话\n"
    "边 = 突触（权重 w）：记忆点之间的关系\n"
    "生长 = 新节点 / 新边（谁决定？写门 gate）\n"
    "剪 = 断边 / 删节点（不用 / 低可信 / 错；封藏可撤）\n"
    "读 = 检索（扩散 · 黏菌 · 预加载）→ 四槽[3]\n"
    "慢循环（睡）= replay → 固化 / 整合",
    fs=7.9, fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")

box(ax, 79, 60.5, 38, 9.5,
    "【大脑皮层 = 大模型】\n"
    "Transformer block × N（D / 层数可扩）\n"
    "同词表 · 同序列 · 同一套注意力",
    fs=8.2, fc="#eef4ff", ec="#1f3b8b", color="#1f3b8b")

# 两脑区之间的两条虚线（目标接口）
arrow(ax, 74.5, 69.5, 74.5, 65.6, color="#c00000", ls="--")
arrow(ax, 83.5, 65.6, 83.5, 69.5, color="#c00000", ls="--")
ax.text(74.5, 67.5, "memory token", fontsize=7.2, color="#c00000", ha="center", va="center")
ax.text(83.5, 67.5, "write head", fontsize=7.2, color="#c00000", ha="center", va="center")

box(ax, 79, 47.0, 38, 11.5,
    "【两条路，别混】\n"
    "① 现在（蓝实线，在跑）：NSML → 检索 → 四槽[3] → prompt → 云脑生成\n"
    "   （记忆在模型外面；模型看的只是上下文）\n"
    "② 目标（红虚线，未验证）：NSML → memory token → 同一个模型\n"
    "   （DLMPA：M 槽 + 慢 ΔW + 写头；目前 toy 级，生长/剪还没做）",
    fs=7.9, fc="#ffffff", ec="#222222")

box(ax, 79, 30.5, 38, 12.5,
    "【要验的（同参数 · 同算力 · 留出题）】\n"
    "① 固定模型（不长不剪）\n"
    "② 只长不剪 / 只剪不长\n"
    "③ 普通 context / LoRA / RAG\n"
    "④ 去掉哪条机制就掉点，否则不算",
    fs=7.9, fc="#fffdf2", ec="#b8860b")

box(ax, 79, 13.5, 38, 7.5,
    "图例：\n"
    "蓝实线 / 蓝框 = 已在跑（R·Earl 环、NSML、云脑）\n"
    "红虚线 / 红框 = 目标·假设（未验证；不许当已实现）",
    fs=7.6, fc="#ffffff", ec="#666666")

fig.tight_layout()
out = r"G:\DSH RUN\v41_nsml_min\_coop\全新架构图-脑区版-20261221.png"
fig.savefig(out, dpi=100); plt.close(fig)
print("saved", out)
