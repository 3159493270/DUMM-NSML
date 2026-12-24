# -*- coding: utf-8 -*-
"""E4 大模型接入接口 v1 的最小骨架（模型无关；不是真实大模型，不是 AGI）。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MEM_RESERVE = 64
MEM_WRITE, MEM_KEY, MEM_VALUE, MEM_QUERY, MEM_TRUST, MEM_NOWRITE = range(6)


def extend_vocab_meta(base_vocab):
    """返回扩展词表信息和 memory token 绝对 id（不真正改 tokenizer，仅规格）。"""
    base = int(base_vocab)
    return {"base_vocab": base, "added": MEM_RESERVE, "new_vocab": base + MEM_RESERVE,
            "mem_ids": {k: base + v for k, v in
                        (("MEM_WRITE", MEM_WRITE), ("MEM_KEY", MEM_KEY), ("MEM_VALUE", MEM_VALUE),
                         ("MEM_QUERY", MEM_QUERY), ("MEM_TRUST", MEM_TRUST), ("MEM_NOWRITE", MEM_NOWRITE))}}


class MemoryReadGate(nn.Module):
    """q=hidden；k/v=memory token 投影；q/k 共享投影；gate 控制读入。"""
    def __init__(self, d):
        super().__init__(); self.d = d
        self.qk = nn.Linear(d, d); self.v = nn.Linear(d, d); self.gate = nn.Linear(d, 1)
    def forward(self, hidden, memory, mem_mask=None):
        # hidden [B,L,D], memory [B,M,D], mem_mask [B,M] bool (True=valid)
        q = self.qk(hidden); k = self.qk(memory); v = self.v(memory)
        logits = torch.einsum("bld,bmd->blm", q, k) / (self.d ** 0.5)
        if mem_mask is not None:
            logits = logits.masked_fill(~mem_mask[:, None, :], -1e9)
        att = logits.softmax(-1)
        read = torch.einsum("blm,bmd->bld", att, v)
        g = torch.sigmoid(self.gate(hidden))
        return hidden + g * read, g, att


class WriteHead(nn.Module):
    def __init__(self, d, vocab):
        super().__init__(); self.proj = nn.Linear(d, vocab)
    def forward(self, hidden):
        return self.proj(hidden)


def trust_filter(blocks, threshold=0.5):
    """骨架：只保留 trust>=threshold 的 memory blocks。"""
    return [b for b in blocks if float(b.get("trust", 0.0)) >= float(threshold)]


def replay_loss(memory_blocks, current_batch_loss_fn):
    """骨架：memory_blocks 先 trust 过滤；实际训练框架把回放样本与当前 batch 混合算损失。"""
    kept = trust_filter(memory_blocks)
    return {"kept": len(kept), "note": "skeleton: caller mixes kept blocks with current batch in training loop"}
