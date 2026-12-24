# -*- coding: utf-8 -*-
"""gate2c_pilot.py: exploratory Gate 2c pilot (NOT a gate).
Train a small slot reader on the frozen 42-slot / 2185-token KB field, select a
slot, then COPY the selected slot's answer bytes from the field. Modes: mean / gru.
No claim of Gate 2c passage; compare descriptively with the char-bigram baseline.
"""
import json, os, sys, time, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
BASELINE = os.path.join(HERE, "gate2c_baseline_results.json")
OUT = os.path.join(HERE, "gate2c_pilot_results.json")
SEED = 20261221
SEP, EOS, V = 1, 260, 261
D = 128
EPOCHS = 400


def toks(s):
    return list(s.encode("utf-8"))


def parse_field(field):
    slots = []; i = 0
    while i < len(field):
        j = i
        while j < len(field) and field[j] != SEP:
            j += 1
        if j >= len(field):
            break
        k = field[i:j]
        j += 1
        l = j
        while l < len(field) and field[l] != EOS:
            l += 1
        a = field[j:l]
        slots.append((k, a))
        i = l + 1
    return slots


class SlotCopyReader(nn.Module):
    def __init__(self, mode="mean", d=D, scale=10.0):
        super().__init__()
        self.mode = mode
        self.embed = nn.Embedding(V, d)
        if mode == "gru":
            self.q_gru = nn.GRU(d, d, batch_first=True)
            self.k_gru = nn.GRU(d, d, batch_first=True)
        self.scale = scale

    def encode(self, ids_list, gru=None):
        lens = torch.tensor([len(x) for x in ids_list], dtype=torch.long)
        pad = pad_sequence([torch.tensor(x, dtype=torch.long) for x in ids_list], batch_first=True)
        emb = self.embed(pad)
        if self.mode == "mean":
            mask = (pad != 0).float().unsqueeze(-1)
            out = (emb * mask).sum(1) / mask.sum(1).clamp_min(1)
        else:
            packed = pack_padded_sequence(emb, lens, batch_first=True, enforce_sorted=False)
            _, hn = gru(packed)
            out = hn[-1]
        return F.normalize(out, dim=-1)

    def forward(self, qs, keys):
        q = self.encode(qs, getattr(self, "q_gru", None))
        k = self.encode(keys, getattr(self, "k_gru", None))
        return (q @ k.t()) * self.scale


def shuffle_field(kb, g):
    # slot order can be shuffled in the field; training labels follow
    order = torch.randperm(len(kb), generator=g).tolist()
    field = []
    answer_bytes = []
    for idx in order:
        x = kb[idx]
        key = toks(x["q"]); ans = toks(x["a"])
        field += key + [SEP] + ans + [EOS]
        answer_bytes.append(ans)
    return field, answer_bytes, order


def evaluate(model, items, field_answers, field_keys):
    # field_answers are in field slot order; field_keys too
    qs = [toks(it.get("prompt") or it.get("q")) for it in items]
    with torch.no_grad():
        scores = model(qs, field_keys)
        pred = scores.argmax(dim=-1).tolist()
    rows = []
    for it, q, p in zip(items, qs, pred):
        ans = bytes(field_answers[p]).decode("utf-8", errors="replace")
        must = it.get("must_contain") or []
        rows.append({"id": it["id"], "q": it.get("prompt") or it.get("q"),
                     "gold": it.get("answer", it.get("a")), "pred_slot": p,
                     "pred_answer": ans,
                     "must_contain": all(m in ans for m in must),
                     "exact": ans.strip() == (it.get("answer", it.get("a")) or "").strip()})
    return rows


def run_mode(mode, man, baseline):
    t0 = time.time()
    torch.manual_seed(SEED)
    kb = man["kb"]; n = len(kb)
    slot_id_to_idx = {x["id"]: i for i, x in enumerate(kb)}
    # training field / answers in canonical KB order
    field = []; field_ans = []; field_keys = []
    for x in kb:
        key = toks(x["q"]); ans = toks(x["a"])
        field += key + [SEP] + ans + [EOS]
        field_keys.append(key); field_ans.append(ans)
    parsed = parse_field(field)
    assert len(parsed) == 42 and len(field) == 2185
    assert [p[0] for p in parsed] == field_keys and [p[1] for p in parsed] == field_ans

    train = man["train_queries"]
    train_qs = [toks(x["prompt"]) for x in train]
    train_y = torch.tensor([slot_id_to_idx[x["slot"]] for x in train], dtype=torch.long)
    model = SlotCopyReader(mode=mode)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for ep in range(1, EPOCHS + 1):
        scores = model(train_qs, field_keys)
        loss = F.cross_entropy(scores, train_y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if ep % 100 == 0:
            with torch.no_grad():
                acc = float((scores.argmax(-1) == train_y).float().mean())
            print(f"{mode} ep{ep} loss {losses[-1]:.4f} train_slot_acc {acc:.4f}", flush=True)
    results = {"mode": mode, "epochs": EPOCHS, "train_loss_last100": round(sum(losses[-100:]) / 100, 4),
               "params": sum(p.numel() for p in model.parameters()), "elapsed_s": round(time.time() - t0, 2), "splits": {}}
    for split in ("P17", "R15", "clean32", "fam_clean"):
        rows = evaluate(model, man[split], field_ans, field_keys)
        nrow = len(rows)
        results["splits"][split] = {
            "n": nrow,
            "must_contain": round(sum(r["must_contain"] for r in rows) / nrow, 4),
            "exact": round(sum(r["exact"] for r in rows) / nrow, 4),
            "items": rows,
        }
    results["baseline_retrieval_clean32"] = baseline["splits"]["clean32"]["retrieval_must_contain"]
    return results


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    baseline = json.load(open(BASELINE, encoding="utf-8"))
    out = {"note": "Gate 2c pilot (NOT a gate): field slot reader + copy from field; 1 seed; no B/C/D; no claim of Gate2c passage",
           "seed": SEED, "field_tokens": 2185, "kb_slots": 42, "modes": {}}
    for mode in ("mean", "gru"):
        r = run_mode(mode, man, baseline)
        out["modes"][mode] = r
        print("MODE", mode, {k: {kk: vv for kk, vv in r["splits"][k].items() if kk != "items"} for k in ("P17", "R15", "clean32", "fam_clean")}, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
