# -*- coding: utf-8 -*-
"""Pre-registered v7: general masked read operator (no hard-coded 0:8:2).
Keys = image/graphic/video modality tokens; values = next (audio) position;
query = last position. Train N=4 pairs only, evaluate N=2/4/6. Toy only."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import (VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE,
                   UnifiedTokenField, FieldToken)
from field_model import FieldModel
from field_multimodal_v5_train import KEY_POOL

SEEDS = [20261321, 20261322, 20261323]
AUD = OFFSET["audio"]; QUERY = 63; TEXT_MID = MODALITY_IDS["text"]
KEY_MIDS = [MODALITY_IDS[m] for m in ("image", "graphic", "video")]


class GeneralReadModel(nn.Module):
    def __init__(self, d=48, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES)):
        super().__init__()
        self.d = d
        self.encoder = FieldModel(vocab_size=vocab_size, num_modalities=num_modalities, d=d)
        self.q_proj = nn.Linear(d, d); self.k_proj = nn.Linear(d, d); self.v_proj = nn.Linear(d, d)
        self.read_head = nn.Linear(d, vocab_size); self.write_head = nn.Linear(d, vocab_size)

    def forward(self, token_ids, modality_ids):
        H = self.encoder.encode(token_ids, modality_ids)  # [B,L,d]
        B, L, _ = H.shape
        q = self.q_proj(H[:, -1])
        K = self.k_proj(H[:, :-1])      # candidate key positions 0..L-2
        V = self.v_proj(H[:, 1:])       # value at i+1 for a key at i
        is_key = torch.isin(modality_ids[:, :-1], torch.tensor(KEY_MIDS, device=modality_ids.device))
        # exclude the query marker (text) and anything at/after the query key
        pos = torch.arange(L - 1, device=H.device).unsqueeze(0)
        is_key = is_key & (pos < (L - 2))
        scores = torch.einsum("bd,bkd->bk", q, K) / (self.d ** 0.5)
        scores = scores.masked_fill(~is_key, -1e9)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, V)
        return self.read_head(r), self.write_head(r), attn


def make_episode(rng, n_pairs=4):
    idx = rng.choice(len(KEY_POOL), n_pairs, replace=False).tolist()
    keys = [KEY_POOL[i] for i in idx]
    vs = rng.integers(0, 16, n_pairs).tolist()
    qi = int(rng.integers(0, n_pairs))
    seq, mods = [], []
    for k, v in zip(keys, vs):
        seq += [k[3], AUD + v]; mods += [k[1], MODALITY_IDS["audio"]]
    seq.append(QUERY); mods.append(TEXT_MID)
    seq.append(keys[qi][3]); mods.append(keys[qi][1])
    return seq, mods, AUD + vs[qi], {"keys": keys, "vals": vs, "qi": qi, "n_pairs": n_pairs}


def make_batch(rng, n_pairs=4, n=32):
    rows = [make_episode(rng, n_pairs) for _ in range(n)]
    return (torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
            torch.tensor([r[2] for r in rows]))


def eval_episode(model, rng, n_pairs):
    seq, mods, target, meta = make_episode(rng, n_pairs)
    x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
    with torch.no_grad():
        rl, wl, attn = model(x, m)
        r = int(rl.argmax(-1).item()); w = int(wl.argmax(-1).item())
        conf = float(F.softmax(wl, dim=-1).max())
    return {"seq": seq, "mods": mods, "target": target, "meta": meta,
            "read_pred": r, "write_pred": w, "write_conf": conf,
            "read_ok": bool(r == target), "write_ok": bool(w == target), "attn": attn[0].tolist()}


def field_from_arrays(seq, mods):
    fld = UnifiedTokenField()
    for i, (tid, mid) in enumerate(zip(seq, mods)):
        fld.tokens.append(FieldToken(int(tid), MODALITIES[mid], int(mid), "field", int(tid) % STRIDE, i))
    fld.assert_unified(); return fld


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_general_read_preregistration.md", "seeds": SEEDS,
           "train_n_pairs": 4, "eval_n_pairs": [2, 4, 6], "steps": 800, "batch": 32,
           "eval_n": 200, "random_baseline": 1 / 16,
           "criterion": "N=4 read/write mean >= .80, every seed >= .70; N=2,N=6 mean >= .60",
           "v5_preserved": "field_multimodal_v5_results.json", "runs": []}
    t0 = time.time()
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = GeneralReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []
        for step in range(800):
            x, m, y = make_batch(rng, 4, 32)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        model.eval()
        row = {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
               "train_loss_first": round(losses[0], 4), "train_loss_last": round(losses[-1], 4)}
        for n in (2, 4, 6):
            erng = np.random.default_rng(20261330 + n)
            ev = [eval_episode(model, erng, n) for _ in range(200)]
            row["read_acc_n%d" % n] = round(sum(e["read_ok"] for e in ev) / 200, 4)
            row["write_acc_n%d" % n] = round(sum(e["write_ok"] for e in ev) / 200, 4)
            row["conf_n%d" % n] = round(float(np.mean([e["write_conf"] for e in ev])), 5)
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_general_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback / next-turn at N=4 on seed1
    model = GeneralReadModel(d=48); model.load_state_dict(torch.load(
        os.path.join(HERE, "field_general_seed%d.pt" % SEEDS[0]), map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261340); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng, 4)
        if e["write_conf"] < 0.90: continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        keys = e["meta"]["keys"]; vs = e["meta"]["vals"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY)
        k = keys[ni]; fld.append(k[0], "query_key", k[2])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == AUD + vs[ni]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_general_field.json")); saved = True
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_general_field.json"}
    for n in (2, 4, 6):
        res["mean_read_n%d" % n] = round(float(np.mean([r["read_acc_n%d" % n] for r in res["runs"]])), 4)
        res["mean_write_n%d" % n] = round(float(np.mean([r["write_acc_n%d" % n] for r in res["runs"]])), 4)
    res["passed"] = bool(
        res["mean_read_n4"] >= .80 and min(r["read_acc_n4"] for r in res["runs"]) >= .70 and
        res["mean_write_n4"] >= .80 and min(r["write_acc_n4"] for r in res["runs"]) >= .70 and
        res["mean_read_n2"] >= .60 and res["mean_read_n6"] >= .60 and
        res["mean_write_n2"] >= .60 and res["mean_write_n6"] >= .60)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("General masked read (keys=image/graphic/video modality; values=audio next position; query=last); "
                   "trained N=4 only, evaluated N=2/4/6; synthetic codebooks/commands; toy only; no page table/captions/teacher; no release.")
    open(os.path.join(HERE, "field_general_read_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
