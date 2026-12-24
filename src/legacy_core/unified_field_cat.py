# -*- coding: utf-8 -*-
"""unified_field_cat.py: minimal internal unified TokenField prototype.
Memory field lives inside the model (registered buffers); prompt + memory tokens share one embedding space.
Writes happen inside forward(); no external mem.write. Cat hidden after write; distractor writes; cat probed after each round.
Pre-registered: DLMPA-TokenField-预注册-20261221.md. Minimal mechanism test; not architecture proof."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CAT = os.path.join(HERE, "asst_cat_crop.png")
MAT = os.path.join(ROOT, "materials_v12", "images")
OUT = os.path.join(HERE, "unified_field_cat_results.json")
THRESH = 150
D = 32
V = 16
# token ids
PAD, B0, B1, HUA, MAO, QI, HENG, SHU = 0, 1, 2, 3, 4, 5, 6, 7
PROMPT = {"画猫": [HUA, MAO], "画棋": [HUA, QI], "画横": [HUA, HENG], "画竖": [HUA, SHU]}
ROLE_KEY, ROLE_VAL = 0, 1


def bits_from(path):
    im = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    return torch.tensor((a < THRESH).astype(np.int64).flatten())


class UnifiedFieldCat(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        with torch.no_grad():
            # fixed token space; stable keys/values
            torch.manual_seed(1234)
            self.embed.weight[:] = torch.randn(V, D) * 0.5
        self.embed.weight.requires_grad_(False)
        self.register_buffer("field_tokens", torch.zeros(0, D))
        self.register_buffer("field_roles", torch.zeros(0, dtype=torch.long))
        self.register_buffer("field_groups", torch.zeros(0, dtype=torch.long))
        self.register_buffer("field_active", torch.zeros(0, dtype=torch.bool))
        self.next_group = 0
        self.grow_events = 0

    def field_size(self): return int(self.field_tokens.shape[0])

    @torch.no_grad()
    def _append(self, tokens, roles, group):
        n = tokens.shape[0]
        self.field_tokens = torch.cat([self.field_tokens, tokens], 0)
        self.field_roles = torch.cat([self.field_roles, roles], 0)
        self.field_groups = torch.cat([self.field_groups, torch.full((n,), group, dtype=torch.long)], 0)
        self.field_active = torch.cat([self.field_active, torch.ones(n, dtype=torch.bool)], 0)
        self.grow_events += n

    @torch.no_grad()
    def _write(self, prompt_ids, bits):
        # 写入在模型内部：key = 提示词平均 embedding；value = 1024 个 bit token embedding；同一个 D 维场
        p = self.embed(torch.tensor(prompt_ids, dtype=torch.long))  # [P,D]
        key = p.mean(0, keepdim=True)                                # [1,D]
        vals = self.embed(bits.long().clamp(0, 1) + 1)               # 1→B0, 2→B1; [1024,D]
        g = self.next_group
        self._append(torch.cat([key, vals], 0),
                     torch.cat([torch.tensor([ROLE_KEY]), torch.full((vals.shape[0],), ROLE_VAL)], 0), g)
        self.next_group += 1
        return g

    def forward(self, prompt_ids, write_bits=None, mem_on=True):
        if write_bits is not None:
            self._write(prompt_ids, write_bits)
        if not mem_on or self.field_tokens.shape[0] == 0:
            return torch.zeros(1024, 2)
        q = self.embed(torch.tensor(prompt_ids, dtype=torch.long)).mean(0)  # [D]
        key_mask = (self.field_roles == ROLE_KEY) & self.field_active
        if not bool(key_mask.any()):
            return torch.zeros(1024, 2)
        keys = self.field_tokens[key_mask]; kg = self.field_groups[key_mask]
        sim = (q @ keys.t()) / (D ** 0.5)
        gi = int(torch.argmax(sim).item()); group = int(kg[gi].item())
        val_mask = (self.field_roles == ROLE_VAL) & (self.field_groups == group) & self.field_active
        vals = self.field_tokens[val_mask]
        bit_emb = self.embed(torch.tensor([B0, B1], dtype=torch.long))  # fixed bit token embeddings
        logits = (vals @ bit_emb.t()) / (D ** 0.5)                     # [1024,2]
        return logits


def bit_acc(logits, target):
    pred = logits.argmax(-1)
    return round(float((pred == target).float().mean()), 4), int((pred == target).sum())


def main():
    torch.manual_seed(20261221)
    m = UnifiedFieldCat()
    tasks = {p: bits_from(CAT) for p in ["画猫"]}
    tasks["画棋"] = bits_from(os.path.join(MAT, "checker_0.png"))
    tasks["画横"] = bits_from(os.path.join(MAT, "horizontal_0.png"))
    tasks["画竖"] = bits_from(os.path.join(MAT, "vertical_0.png"))
    # round 0: write cat inside forward; hide cat afterwards
    with torch.no_grad(): m.forward(PROMPT["画猫"], write_bits=tasks["画猫"])
    with torch.no_grad():
        logits = m.forward(PROMPT["画猫"], mem_on=True); acc0, ok0 = bit_acc(logits, tasks["画猫"])
        off0, _ = bit_acc(m.forward(PROMPT["画猫"], mem_on=False), tasks["画猫"])
    records = [{"round": 0, "cat_bit_acc": acc0, "cat_correct_bits": ok0, "memoff_bit_acc": off0,
                "field_tokens": m.field_size()}]
    print("round 0 cat", acc0, "off", off0, "field", m.field_size(), flush=True)
    dist = ["画棋", "画横", "画竖"]
    for rnd in range(1, 6):
        with torch.no_grad():
            for k in range(3):
                name = dist[(rnd + k) % 3]
                m.forward(PROMPT[name], write_bits=tasks[name])
            acc, ok = bit_acc(m.forward(PROMPT["画猫"], mem_on=True), tasks["画猫"])
            off, _ = bit_acc(m.forward(PROMPT["画猫"], mem_on=False), tasks["画猫"])
        records.append({"round": rnd, "cat_bit_acc": acc, "cat_correct_bits": ok,
                        "memoff_bit_acc": off, "field_tokens": m.field_size()})
        print(f"round {rnd} cat {acc} off {off} field {m.field_size()}", flush=True)
    # final read all remembered tasks; state_dict contains field
    final = {}
    with torch.no_grad():
        for name in ["画猫", "画棋", "画横", "画竖"]:
            acc, ok = bit_acc(m.forward(PROMPT[name], mem_on=True), tasks[name])
            final[name] = {"bit_acc": acc, "correct_bits": ok}
    sd = m.state_dict()
    res = {"note": "minimal internal unified TokenField: field_tokens/roles/groups/active are model buffers; writes happen inside forward; no external mem.write; no cap/prune; fixed token embedding",
           "pre_registration": "DLMPA-TokenField-预注册-20261221.md",
           "field_tokens": m.field_size(), "state_dict_has_field_tokens": "field_tokens" in sd,
           "state_dict_field_shape": list(sd["field_tokens"].shape),
           "records": records, "final_tasks": final,
           "embedding_trainable": bool(m.embed.weight.requires_grad)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"state_dict_has_field_tokens": res["state_dict_has_field_tokens"],
                                "field_tokens": m.field_size(), "records": records,
                                "final_tasks": final}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
