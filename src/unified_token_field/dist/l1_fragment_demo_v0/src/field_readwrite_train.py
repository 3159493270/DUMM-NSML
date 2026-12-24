# -*- coding: utf-8 -*-
"""Pre-registered v2: train read + write heads on ONE flat unified field, then
write predicted token back to the same field and do a next-turn read.
v0 negative and v1 read result are preserved separately; toy only, no release."""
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

SEEDS = [20261251, 20261252, 20261253]
OFF = OFFSET["xiangyuan"]; TEXT_MID = MODALITY_IDS["text"]; ATOM_MID = MODALITY_IDS["xiangyuan"]
QUERY = 63


class FieldReadWriteModel(nn.Module):
    def __init__(self, d=48, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES)):
        super().__init__()
        self.d = d
        self.encoder = FieldModel(vocab_size=vocab_size, num_modalities=num_modalities, d=d)
        self.q_proj = nn.Linear(d, d); self.k_proj = nn.Linear(d, d); self.v_proj = nn.Linear(d, d)
        self.read_head = nn.Linear(d, vocab_size)
        self.write_head = nn.Linear(d, vocab_size)

    def forward(self, token_ids, modality_ids):
        H = self.encoder.encode(token_ids, modality_ids)
        q = self.q_proj(H[:, -1])
        k = self.k_proj(H[:, 0:8:2])
        v = self.v_proj(H[:, 1:8:2])
        scores = torch.einsum("bd,bkd->bk", q, k) / (self.d ** 0.5)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, v)
        return self.read_head(r), self.write_head(r), attn


def make_episode(rng):
    ks = rng.choice(list(range(8)), 4, replace=False).tolist()
    vs = rng.integers(10, 18, 4).tolist()
    qi = int(rng.integers(0, 4))
    seq, mods = [], []
    for k, v in zip(ks, vs):
        seq += [OFF + k, OFF + v]; mods += [ATOM_MID, ATOM_MID]
    seq.append(QUERY); mods.append(TEXT_MID)
    seq.append(OFF + ks[qi]); mods.append(ATOM_MID)
    return seq, mods, OFF + vs[qi], {"keys": ks, "vals": vs, "qi": qi}


def make_batch(rng, n=32):
    rows = [make_episode(rng) for _ in range(n)]
    return (torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
            torch.tensor([r[2] for r in rows]))


def eval_episode(model, rng):
    seq, mods, target, meta = make_episode(rng)
    x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
    with torch.no_grad():
        rl, wl, attn = model(x, m)
        r = int(rl.argmax(-1).item()); w = int(wl.argmax(-1).item())
        conf = float(F.softmax(wl, dim=-1).max())
    return {"seq": seq, "mods": mods, "target": target, "meta": meta,
            "read_pred": r, "write_pred": w, "write_conf": conf,
            "read_ok": bool(r == target), "write_ok": bool(w == target),
            "attn": attn[0].tolist()}


def field_from_arrays(seq, mods):
    fld = UnifiedTokenField()
    for i, (tid, mid) in enumerate(zip(seq, mods)):
        fld.tokens.append(FieldToken(int(tid), MODALITIES[mid], int(mid), "field", int(tid) % STRIDE, i))
    fld.assert_unified(); return fld


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_readwrite_preregistration.md", "seeds": SEEDS, "steps": 800,
           "batch": 32, "eval_n": 200, "random_baseline": 0.125,
           "criterion": "read_acc and write_acc mean >= .90 and every seed >= .80",
           "v0_negative_preserved": {"mean_normal": 0.3883, "passed": False, "file": "field_recall_results.json"},
           "v1_read_preserved": {"mean_normal": 1.0, "passed": True, "file": "field_read_results.json"},
           "runs": []}
    t0 = time.time(); eval_rng = np.random.default_rng(20261250)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldReadWriteModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        losses = []
        for step in range(800):
            x, m, y = make_batch(rng, 32)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        # eval fixed 200
        model.eval()
        ev = [eval_episode(model, eval_rng) for _ in range(200)]
        read_acc = sum(x["read_ok"] for x in ev) / 200
        write_acc = sum(x["write_ok"] for x in ev) / 200
        conf = float(np.mean([x["write_conf"] for x in ev]))
        row = {"seed": seed, "read_acc": round(read_acc, 4), "write_acc": round(write_acc, 4),
               "write_conf_mean": round(conf, 5), "params": sum(p.numel() for p in model.parameters()),
               "train_loss_first": round(losses[0], 4), "train_loss_last": round(losses[-1], 4)}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_readwrite_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    # writeback -> next-turn read on 40 episodes (fresh fixed RNG)
    wb_rng = np.random.default_rng(20261260)
    model = FieldReadWriteModel(d=48); model.load_state_dict(
        torch.load(os.path.join(HERE, "field_readwrite_seed%d.pt" % SEEDS[0]), map_location="cpu"))
    model.eval()
    done = 0; next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng)
        if e["write_conf"] < 0.90:
            continue
        fld = field_from_arrays(e["seq"], e["mods"])
        # write predicted token back to the SAME field
        tid = e["write_pred"]; fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ks = e["meta"]["keys"]; vs = e["meta"]["vals"]; qi = e["meta"]["qi"]
        ni = (qi + 1) % 4   # next query key in the same field
        fld.append("text", "byte", QUERY)
        fld.append("xiangyuan", "query_key", ks[ni])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            # model returns [B, vocab] (no time dim); use batch row, not rl[0,-1]
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == OFF + vs[ni]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_readwrite_field.json")); saved = True
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_readwrite_field.json",
                        "bugfix_note": "An earlier run used rl[0,-1] (scalar last vocab logit) and got 0/40; fixed to rl[0].argmax(). Old result preserved as field_readwrite_results_buggy_nextturn0.json."}
    read = [r["read_acc"] for r in res["runs"]]; write = [r["write_acc"] for r in res["runs"]]
    res["mean_read_acc"] = round(float(np.mean(read)), 4)
    res["mean_write_acc"] = round(float(np.mean(write)), 4)
    res["passed"] = bool(np.mean(read) >= .90 and min(read) >= .80 and np.mean(write) >= .90 and min(write) >= .80)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("Train read+write heads on ONE flat field; writeback appends predicted value to same field; "
                   "next-turn read in same field; toy only, not full T2/T3/T4/T5, no captions/teacher/page table; no release.")
    open(os.path.join(HERE, "field_readwrite_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
