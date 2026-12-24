# -*- coding: utf-8 -*-
"""开源大模型底层计算图（第一性原理，无比喻）+ 他的“记忆模态/生长”插入点（假设，虚线）
输出：llm_底层计算图-20261221.png / llm_记忆模态插入点-20261221.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def box(ax, cx, cy, w, h, text, fc="#ffffff", ec="#222222", fs=9.5, ls="-", lw=1.2, color="#111111", weight="normal"):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=0.6",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, zorder=3)

def arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.3):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1))

def fig1():
    fig, ax = plt.subplots(figsize=(16, 19), dpi=100)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("开源大模型（dense Transformer 解码器）底层计算图 —— 每个框是一个张量运算，没有比喻",
                 fontsize=15, pad=10)
    # 顶
    box(ax, 30, 96, 54, 3.2, "输入：token ids  [B, T]（整数）")
    arrow(ax, 30, 94.4, 30, 92.6)
    box(ax, 30, 90.8, 54, 3.6, "Embedding 查表：V×D 的矩阵，一个 token 一行向量 → x [B,T,D]")
    arrow(ax, 30, 89.0, 30, 87.2)
    # 外层 N 层框
    p = FancyBboxPatch((3, 33.5), 54, 53.2, boxstyle="round,pad=0.25,rounding_size=0.8",
                       fc="#f5f8ff", ec="#1f3b8b", lw=2.0, zorder=0)
    ax.add_patch(p)
    ax.text(30, 84.9, "× N 层（每层结构完全一样；7B 模型 N≈32）", ha="center", va="center", fontsize=11, color="#1f3b8b", weight="bold")
    rows = [
        (81.5, "① RMSNorm(x) → xn   [B,T,D]   （参数 γ：D 个）"),
        (77.0, "② q = xn·Wq，k = xn·Wk，v = xn·Wv → [B,T,H,d]（GQA：K/V 的头更少）"),
        (72.5, "③ RoPE：对 q、k 旋转（乘 sin/cos，不学参数）"),
        (68.0, "④ scores = q·kᵀ/√d → [B,H,T,T]，加因果遮罩（只看前文）"),
        (63.5, "⑤ attn = softmax(scores) → [B,H,T,T]"),
        (59.0, "⑥ y = attn·v → 拼头 → ·Wo → y [B,T,D]"),
        (54.5, "x = x + y   （残差）"),
        (50.0, "⑦ RMSNorm(x) → xn2   [B,T,D]"),
        (45.5, "⑧ FFN（SwiGLU）：h = (SiLU(xn2·Wg) ⊙ (xn2·Wu))·Wd → [B,T,D]"),
        (41.0, "x = x + h   （残差）"),
        (36.0, "神经元 = D 的每一维 / FF 的每一维 / 每个头｜MoE 版：FFN→E 个专家+router，每 token 选 top-k"),
    ]
    for y, t in rows:
        box(ax, 30, y, 50, 2.9, t, fs=8.6)
    # 箭头贯穿左侧
    for a, b in [(81.5, 77.0), (77.0, 72.5), (72.5, 68.0), (68.0, 63.5), (63.5, 59.0), (59.0, 54.5),
                 (54.5, 50.0), (50.0, 45.5), (45.5, 41.0), (41.0, 36.0)]:
        arrow(ax, 4.8, a - 1.45, 4.8, b + 1.45)
    # 下半
    box(ax, 30, 29.5, 54, 3.6, "Final RMSNorm → lm_head（D×V，常与 Embedding 共享同一个矩阵）→ logits [B,T,V]")
    arrow(ax, 30, 33.3, 30, 31.5)
    box(ax, 30, 24.5, 54, 3.0, "softmax → 下一个 token 的概率分布 → 采样 → 接回下一轮输入（自回归）")
    arrow(ax, 30, 27.7, 30, 26.1)
    box(ax, 30, 18.8, 54, 3.2, "训练时：loss = 交叉熵(预测下一个 token) → 反向传播 → 改所有 W；训练完 W 就冻结", fc="#fff8e1", ec="#8a6d00")
    box(ax, 30, 13.2, 54, 3.2, "推理时：W 一律不动。会变的只有 KV cache（每步多一格 [B,H,d]，就是“上下文”）", fc="#fff8e1", ec="#8a6d00")
    box(ax, 30, 6.5, 54, 3.4, "这里没有脑区、没有记忆、没有意识：只有矩阵乘、softmax、加法，加一次反向传播", fc="#ffe8e8", ec="#a00", color="#a00", weight="bold")
    # 右栏
    ax.text(82.5, 97.5, "参数都放在哪（Llama-2-7B 量级：D=4096, N=32, FF=11008, V=32000）",
            ha="center", va="center", fontsize=10, weight="bold")
    rbox = [
        (92.5, "Embedding：V×D = 32000×4096 ≈ 0.13B（token id → 向量）"),
        (85.0, "每层注意力：4·D² = 4×4096² ≈ 67M（Wq、Wk、Wv、Wo 四个矩阵）"),
        (77.5, "每层 FFN：3·D·FF = 3×4096×11008 ≈ 135M（Wg、Wu、Wd）"),
        (70.0, "× 32 层 ≈ (67+135)M × 32 ≈ 6.47B"),
        (62.5, "输出头 lm_head：D×V ≈ 0.13B（通常与 Embedding 共享）"),
        (55.0, "总量 ≈ 6.7B = 6.7×10^9 个浮点数（67 亿）；注意力+FFN 占 96%"),
        (44.0, "参数 = 矩阵里的每一个数（≈ 突触）\n神经元 = 隐藏维的每一维 / FF 的每一维 / 每个头\n“一层” = 一个 block，N 层同构叠起来"),
        (29.0, "注意力是它唯一的“看上下文”的方式：\n每层、每个 token 都要和前面 T 个 token 两两打分"),
        (15.0, "自回归：一次只预测下一个 token；\n把它接回输入，再算下一次；没有别的循环"),
    ]
    for y, t in rbox:
        box(ax, 82.5, y, 31, 4.8 if "\n" not in t else 6.4, t, fs=8.2, fc="#f7f7f7")
    fig.tight_layout()
    out = r"G:\DSH RUN\v41_nsml_min\_coop\llm_底层计算图-20261221.png"
    fig.savefig(out, dpi=100); plt.close(fig)
    print("saved", out)

def fig2():
    fig, ax = plt.subplots(figsize=(16, 13), dpi=100)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("你的想法（记忆模态区 / 生长神经元·连断突触）插在哪 —— 红虚线=假设，未实现，未验证",
                 fontsize=14, pad=8)
    # 左流程
    box(ax, 32, 95.5, 58, 3.2, "输入 tokens：可含 memory token（[MW][MK][MV][MQ]）→ ids [B,T]")
    arrow(ax, 32, 93.8, 32, 92.0)
    box(ax, 32, 90.3, 58, 3.0, "Embedding V×D → x [B,T,D]（memory token 也走同一张表、同一套向量）")
    p = FancyBboxPatch((2.5, 27.0), 59, 61.5, boxstyle="round,pad=0.25,rounding_size=0.8",
                       fc="#f5f8ff", ec="#1f3b8b", lw=2.0, zorder=0)
    ax.add_patch(p)
    ax.text(32, 86.0, "同一个 decoder block × N 层（现有开源大模型的全部结构）", ha="center", va="center", fontsize=10.5, color="#1f3b8b", weight="bold")
    box(ax, 32, 81.0, 54, 3.0, "RMSNorm → 注意力（读当前序列）→ 残差")
    box(ax, 32, 76.0, 54, 3.0, "RMSNorm → FFN → 残差")
    # 红框：记忆模态区
    box(ax, 32, 52.0, 54, 35.0, "", fc="#fff4f4", ec="#c00000", ls="--", lw=1.8)
    ax.text(32, 68.5, "【假设】记忆模态区 M：可生长的图（由 block 内部读写）", ha="center", va="center", fontsize=10, color="#c00000", weight="bold")
    lines = [
        (64.0, "节点 = 神经元 / 记忆槽（记忆点）：可增可删"),
        (59.4, "边 = 突触权重 w：可连可断（非 0 → 0）"),
        (53.5, "读：MemRead(h, M) → 拼进注意力的 K/V，或加成一路跨注意力"),
        (48.4, "写：gate(h) 决定 → 新开节点 / 新连边 / 改已有权"),
        (43.4, "剪：Prune（按使用率/贡献）→ 断边 / 删节点"),
        (38.2, "代价：长/剪会改张量形状 → GPU 要重编译、重排显存"),
    ]
    for y, t in lines:
        ax.text(32, y, t, ha="center", va="center", fontsize=8.8, color="#7a0000")
    arrow(ax, 32, 83.5, 32, 74.5, color="#1f3b8b")
    arrow(ax, 14, 69.0, 14, 80.5, color="#c00000", ls="--")   # M→注意力(读)
    ax.text(16.2, 75.0, "读", fontsize=9, color="#c00000")
    arrow(ax, 50, 80.5, 50, 69.0, color="#c00000", ls="--")   # 写回
    ax.text(51.5, 75.0, "写", fontsize=9, color="#c00000")
    # 底
    box(ax, 32, 22.5, 58, 3.2, "输出头：lm_head D×V → 旁边并列挂 write head：hidden → memory token logits（是否写由 gate 定）", fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
    box(ax, 32, 16.5, 58, 3.2, "训练之外（慢循环）：replay 旧记忆 → 固化 M → 低频改 W（保留损失/信任门）", fc="#fff4f4", ec="#c00000", ls="--", color="#7a0000")
    box(ax, 32, 8.5, 58, 4.2, "全部是假设，没实现；要过：同参数同算力对照 + 留出题 + A→B→C 旧技能保留 + 去掉哪条就掉点",
        fc="#ffe8e8", ec="#a00", color="#a00", weight="bold", fs=9)
    # 右栏
    ax.text(82, 96.5, "一一对应", fontsize=11, weight="bold")
    rbox = [
        (90.5, "神经元 → 隐藏维 D 的每一维、FF 的每一维、每个头"),
        (83.5, "突触 → 权重矩阵里的每个数（现在是密集的：全连着）"),
        (76.5, "长神经元 → 给某个矩阵加一行/一列（D→D+1）"),
        (69.5, "连突触 → 把新/旧连接从 0 改成非 0"),
        (62.5, "断突触 → 权重→0 / 掩码 / 删行列（剪枝）"),
        (54.5, "记忆模态区 → 现有大模型里【没有】——要新加\n它若成立，就是第 4 个“区”：词表+注意力+FFN+记忆区"),
        (43.0, "必须对照（同一总参数量）：\n① 固定模型（不长不剪）\n② 只长不剪 / 只剪不长\n③ 普通 context / LoRA / RAG"),
        (29.0, "老实说要过的坎：\n· GPU 怕形状变（重编译、内存碎片）\n· 生长是离散决定，没梯度\n· 同参数下可能赢不了固定模型"),
        (15.0, "所以：先在小块上验证“会长真的有用”，\n再谈把它插进大模型。"),
    ]
    for y, t in rbox:
        box(ax, 82, y, 32, 5.4 if "\n" not in t else 8.0, t, fs=8.3, fc="#f7f7f7")
    fig.tight_layout()
    out = r"G:\DSH RUN\v41_nsml_min\_coop\llm_记忆模态插入点-20261221.png"
    fig.savefig(out, dpi=100); plt.close(fig)
    print("saved", out)

if __name__ == "__main__":
    fig1(); fig2()
