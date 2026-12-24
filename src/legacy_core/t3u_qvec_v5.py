# -*- coding: utf-8 -*-
"""T3UQVec: 20M T3U variant with direct query-key token embedding read (qvec)
and optional NSML page writeback inside run(). Model-class form of qfix9-11;
diagnostic model, not full v5/factory."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import t3u_nsml_read_node as tr


class DGRU(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.D = g.hidden_size
        self.weight_ih = nn.Parameter(g.weight_ih_l0.detach().clone())
        self.weight_hh = nn.Parameter(g.weight_hh_l0.detach().clone())
        self.bias_ih = nn.Parameter(g.bias_ih_l0.detach().clone())
        self.bias_hh = nn.Parameter(g.bias_hh_l0.detach().clone())

    def forward(self, x):
        B, L, D = x.shape
        h = torch.zeros(B, self.D, device=x.device, dtype=x.dtype)
        out = []
        for t in range(L):
            gi = F.linear(x[:, t, :], self.weight_ih, self.bias_ih)
            gh = F.linear(h, self.weight_hh, self.bias_hh)
            r = torch.sigmoid(gi[:, :D] + gh[:, :D])
            z = torch.sigmoid(gi[:, D:2 * D] + gh[:, D:2 * D])
            n = torch.tanh(gi[:, 2 * D:] + r * gh[:, 2 * D:])
            h = (1 - z) * n + z * h
            out.append(h)
        return torch.stack(out, 1), None


class T3UQVec(tr.T3U):
    def __init__(self):
        super().__init__()
        self.slot_bias = nn.Parameter(torch.zeros(4))

    def run(self, ep, control="full", write_nsml=False):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        cue_id = ids[-1]
        tag_ids = ids[ep["block_tag_positions"]]
        pidx = (tag_ids == cue_id).float().argmax()
        h1 = self.backbone_h(ids, types, pos, type_zero=False)
        wp = ep["write_positions"]
        key_logits = self.key_head(h1[wp]); val_logits = self.value_head(h1[wp])
        key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
        ids2 = ids.clone(); types2 = types.clone()
        ids2[ep["mem_key_positions"]] = key_pred
        ids2[ep["mem_value_positions"]] = tr.MEMORY_LO + val_pred
        self.mem_field = torch.stack([key_pred, tr.MEMORY_LO + val_pred], dim=1).flatten().detach()
        if write_nsml:
            idx = int(self.nsml_count.item())
            if idx < self.nsml_pages.shape[0]:
                self.nsml_pages[idx].copy_(self.mem_field)
                self.nsml_count[0] = idx + 1
        for p in wp.tolist():
            ids2[p - 4:p + 1] = tr.PAD
            types2[p - 4:p + 1] = tr.T_PAD
        if control == "no_memory":
            ids2[ep["mem_key_positions"]] = tr.PAD
            ids2[ep["mem_value_positions"]] = tr.PAD
        elif control == "corrupt":
            idx = ep["mem_value_positions"]
            ids2[idx] = torch.roll(ids2[idx].clone(), 1)
        h2 = self.backbone_h(ids2, types2, pos, type_zero=False)
        qpos = ep["mem_query_pos"]
        qvec = self.embed(ids2[qpos])
        mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0)
        read = self.reader(qvec.unsqueeze(0), h2[mem_pos].unsqueeze(0))[0]
        ek = self.embed(ids2[ep["mem_key_positions"]]); ev = self.embed(ids2[ep["mem_value_positions"]])
        logits = (qvec.unsqueeze(0) @ ek.t()) / (self.d ** 0.5)
        logits = logits + self.slot_bias[:logits.shape[-1]].unsqueeze(0)
        alpha = torch.softmax(logits, dim=-1)
        gated = (alpha @ ev)[0]
        Fm = ev.t() @ ek
        if self.training:
            with torch.no_grad():
                self.fast.mul_(0.95).add_(0.05 * Fm / (Fm.norm() + 1e-6))
        mem_last = qvec + read + gated + qvec @ self.fast + qvec @ self.slow
        mem_logits = self.head(mem_last.unsqueeze(0))
        tag_h = h2[ep["block_tag_positions"]]
        q = self.cue_proj(h2[-1]); k = self.tag_proj(tag_h)
        pointer_logits = (q @ k.t()) / (self.d ** 0.5)
        p = torch.softmax(pointer_logits, dim=-1)
        block_feat = p @ h2[ep["block_end_positions"]]
        class_logits = self.class_head(block_feat)
        key_loss = F.cross_entropy(key_logits, ep["key_targets"])
        val_loss = F.cross_entropy(val_logits, ep["value_targets"])
        mem_loss = F.cross_entropy(mem_logits, ep["target_ids"][qpos].unsqueeze(0))
        class_loss = F.cross_entropy(class_logits.unsqueeze(0), ep["target_ids"][-1:])
        return {"class_logits": class_logits, "mem_logits": mem_logits, "pointer_logits": pointer_logits,
                "pidx": pidx, "class_loss": class_loss, "mem_loss": mem_loss,
                "key_loss": key_loss, "value_loss": val_loss,
                "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
                "value_acc": float((val_pred == ep["value_targets"]).float().mean())}


def load_qvec(ckpt_path, map_location="cpu"):
    ck = torch.load(ckpt_path, map_location=map_location)
    model = T3UQVec()
    model.gru = DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"], strict=False)
    return model
