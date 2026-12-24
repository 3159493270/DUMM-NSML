# -*- coding: utf-8 -*-
"""Query-fix probe: from 600+keyhead2, use query-key token embedding directly for
memory attention/read; freeze backbone except head/reader/slow; train 200 mem steps.
Diagnostic only; not full training/20M completion/factory."""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_qfix_results.json")
SEED = 20263401
CKPT = os.path.join(HERE, "scale20m_dml_600.pt")
KEYHEAD = os.path.join(HERE, "scale20m_keyhead2.pt")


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


def run_qfix(self, ep, control="full", write_nsml=False, resolve_duplicates=False):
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
    qvec = self.embed(ids2[qpos])  # direct query-key token embedding
    mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0)
    read = self.reader(qvec.unsqueeze(0), h2[mem_pos].unsqueeze(0))[0]
    ek = self.embed(ids2[ep["mem_key_positions"]]); ev = self.embed(ids2[ep["mem_value_positions"]])
    logits = (qvec.unsqueeze(0) @ ek.t()) / (self.d ** 0.5)
    if getattr(self, "slot_bias", None) is not None:
        logits = logits + self.slot_bias[:logits.shape[-1]].unsqueeze(0)
    if resolve_duplicates:
        keys_list = [int(x) for x in ids2[ep["mem_key_positions"]].tolist()]
        last = {k: i for i, k in enumerate(keys_list)}
        mask = torch.tensor([0.0 if last[k] == i else -1e9 for i, k in enumerate(keys_list)],
                            device=logits.device, dtype=logits.dtype)
        logits = logits + mask.unsqueeze(0)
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


def eval_qfix(model, cards, dev, n_per=2):
    model.eval(); class_acc = {}; pok = ptotal = mem_ok = mem_total = 0
    kw = vw = 0.0; total = 0
    with torch.no_grad():
        for mod in range(4):
            cok = ctotal = 0
            for i in range(n_per):
                c = i % 4
                ep = tr.build_unified(cards, 3000 + i, "A", SEED, modality=mod, cls=c)
                ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
                o = run_qfix(model, ep, "full")
                cok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1]); ctotal += 1
                pok += int(o["pointer_logits"].argmax(-1) == ep["block_idx"]); ptotal += 1
                qpos = ep["mem_query_pos"]
                mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][qpos]); mem_total += 1
                kw += float(o["key_acc"]); vw += float(o["value_acc"]); total += 1
            class_acc[mod] = round(cok / max(1, ctotal), 4)
    return {"class_acc": class_acc, "pointer_acc": round(pok / max(1, ptotal), 4),
            "mem_acc": round(mem_ok / max(1, mem_total), 4),
            "key_acc": round(kw / max(1, total), 4),
            "value_acc": round(vw / max(1, total), 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    kh = torch.load(KEYHEAD, map_location="cpu")
    model.load_state_dict(kh, strict=False)
    model = model.to(dev)
    before = eval_qfix(model, cards, dev)
    model.eval()
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("head.") or n.startswith("reader.") or n == "slow")
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-3)
    losses = []; evals = []; t_all = time.time()
    for step in range(1, 201):
        ph = ("A", "B", "C")[(step - 1) % 3]
        ep = tr.build_unified(cards, (step // 3 + SEED) % 200, ph, SEED)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        out = run_qfix(model, ep, "full")
        loss = out["mem_loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 100, 200):
            ev = eval_qfix(model, cards, dev)
            evals.append({"step": step, "eval": ev})
            print("STEP", step, "loss", round(losses[-1], 4), "mem_acc", ev["mem_acc"],
                  "key_acc", ev["key_acc"], "value_acc", ev["value_acc"], flush=True)
    after = evals[-1]["eval"] if evals else before
    res = {"note": "Diagnostic only: query-key token embedding used for memory read, freeze backbone except head/reader/slow, 200 mem steps; NOT full training/20M completion/factory; no release",
           "params": sum(p.numel() for p in model.parameters()),
           "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "before": before, "after": after, "evals": evals,
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "total_s": round(time.time() - t_all, 1),
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
