# -*- coding: utf-8 -*-
"""v34 最小统一原型骨架：文本/图像 patch/音频帧/memory token 同词表同序列。
仅验证骨架（组装、类型/位置/因果注意力、前向/一步训练）；不声称语义学习/AGI。
"""
import hashlib, json, os
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v34_skeleton_smoke.json")

# 统一词表保留区（示例骨架；真实 tokenizer 接入时再映射）
V = 256
PAD, TEXT, IMG, AUD, MW, MK, MV, MQ, MT = range(9)
# 特殊 token 的 id 区（文本/图像/音频/记忆 token 共用词表；实际由各 tokenizer 填）
WRITE_ID, QUERY_ID, PAD_ID = 250, 251, 252
MAXLEN = 128; D = 64; LAYERS = 2; HEADS = 4


def build_demo_sequence():
    ids = list(range(1, 17))                 # 文本 token
    ty = [TEXT] * 16
    ids += [20, 21, 22, 23]                  # 图像 patch token
    ty += [IMG] * 4
    ids += [40, 41, 42]                      # 音频帧 token
    ty += [AUD] * 3
    # memory token 段：写指令 + key/value 对 + query
    ids += [WRITE_ID, 60, 61, 62, 63, QUERY_ID, 60]
    ty += [MW, MK, MV, MK, MV, MQ, MK]
    return torch.tensor([ids], dtype=torch.long), torch.tensor([ty], dtype=torch.long)


class UnifiedTokenGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D)
        self.typ = nn.Embedding(9, D)
        self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=D, nhead=HEADS, dim_feedforward=128,
                                       dropout=0.0, batch_first=True, activation="gelu")
            for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
    def forward(self, ids, types):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(types) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h)


def whash(m):
    h = hashlib.sha256()
    for k in sorted(m.state_dict()):
        h.update(k.encode()); h.update(m.state_dict()[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    torch.manual_seed(20261220)
    ids, types = build_demo_sequence()
    m = UnifiedTokenGPT()
    params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        logits = m(ids, types)
    print("sequence_len", ids.shape[1], "token_types", sorted(set(types[0].tolist())),
          "logits_shape", tuple(logits.shape), "params", params, flush=True)
    # 仅自监督下一 token smoke 训练（合成序列，非语义/非评测）
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    h0 = whash(m); losses = []
    for step in range(20):
        opt.zero_grad()
        logits = m(ids[:, :-1], types[:, :-1])
        loss = F.cross_entropy(logits[0], ids[0, 1:])
        loss.backward(); opt.step(); losses.append(round(float(loss), 4))
    h1 = whash(m)
    res = {"note": "v34 minimal unified token skeleton smoke only; not semantics/AGI",
           "sequence_len": int(ids.shape[1]), "types_used": sorted(set(types[0].tolist())),
           "params": params, "logits_shape": list(logits.shape),
           "smoke_loss_first_last": [losses[0], losses[-1]],
           "weight_hash_before": h0, "weight_hash_after": h1,
           "weights_changed": h0 != h1,
           "missing": ["real text/image/audio encoders", "native multimodal pretraining",
                       "NSML/R·Earl integration", "real-scale evaluation"]}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
