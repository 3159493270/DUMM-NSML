# -*- coding: utf-8 -*-
"""Pre-registered v3: v2 read/write heads + fast/slow dynamic synapses trained
together on ONE flat field. v0/v1/v2 results preserved; toy only; no release."""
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

SEEDS = [20261261, 20261262, 20261263]
OFF = OFFSET["xiangyuan"]; TEXT_MID = MODALITY_IDS["text"]; ATOM_MID = MODALITY_IDS["xiangyuan"]
QUERY = 63


class DynamicFieldReadWriteModel(nn.Module):
    def __init__(self, d=48, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES)):
        super().__init__()
        self.d = d
        self.encoder = FieldModel(vocab_size=vocab_size, num_modalities=num_modalities, d=d)
        self.q_proj = nn.Linear(d, d); self.k_proj = nn.Linear(d, d); self.v_proj = nn.Linear(d, d)
        self.read_head = nn.Linear(d, vocab_size)
        self.write_head = nn.Linear(d, vocab_size)
        self.register_buffer("fast", torch.zeros(d, d))
        self.register_buffer("slow", torch.zeros(d, d))

    def hidden(self, token_ids, modality_ids):
        H = self.encoder.encode(token_ids, modality_ids)
        return H + torch.matmul(H, self.fast) + torch.matmul(H, self.slow)

    def forward(self, token_ids, modality_ids):
        H = self.hidden(token_ids, modality_ids)
        q = self.q_proj(H[:, -1]); k = self.k_proj(H[:, 0:8:2]); v = self.v_proj(H[:, 1:8:2])
        scores = torch.einsum("bd,bkd->bk", q, k) / (self.d ** 0.5)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, v)
        return self.read_head(r), self.write_head(r), attn

    def fast_update(self, token_ids, modality_ids, decay=0.99, lr=0.005):
        with torch.no_grad():
            h = self.hidden(token_ids, modality_ids)[:, -1].detach()
            self.fast.mul_(decay).add_(torch.outer(h[0], h[0]), alpha=lr)
        return float(self.fast.norm())

    def slow_replay(self, token_ids, modality_ids, replay_lr=0.005):
        with torch.no_grad():
            h = self.hidden(token_ids, modality_ids)[:, -1].detach()
            self.slow.mul_(1.0 - replay_lr).add_(torch.outer(h[0], h[0]), alpha=replay_lr)
        return float(self.slow.norm())


def make_episode(rng):
    ks = rng.choice(list(range(8)), 4, replace=False).tolist()
    vs = rng.integers(10, 18, 4).tolist()
    qi = int(rng.integers(0, 4))
    seq, mods = [], []
    for k, v in zip(ks, vs):
        seq += [OFF + k, OFF + v]; mods += [ATOM_MID, ATOM_MID]
    seq.append(QUERY); mods.append(TEXT_MID); seq.append(OFF + ks[qi]); mods.append(ATOM_MID)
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
    res = {"prereg": "field_dynamic_readwrite_preregistration.md", "seeds": SEEDS,
           "steps": 800, "batch": 32, "eval_n": 200, "random_baseline": 0.125,
           "criterion": "read/write mean >= .90 and every seed >= .80",
           "v2_preserved": {"read": 1.0, "write": 1.0, "writeback_next": 1.0, "file": "field_readwrite_results.json"},
           "runs": []}
    t0 = time.time(); eval_rng = np.random.default_rng(20261270)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = DynamicFieldReadWriteModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        losses = []
        for step in range(800):
            x, m, y = make_batch(rng, 32)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.fast_update(x, m, decay=.99, lr=.005)
            if step % 100 == 99:
                model.slow_replay(x, m, replay_lr=.005)
            losses.append(float(loss.item()))
        model.slow_replay(x, m, replay_lr=.005)
        model.eval()
        ev = [eval_episode(model, eval_rng) for _ in range(200)]
        read_acc = sum(e["read_ok"] for e in ev) / 200
        write_acc = sum(e["write_ok"] for e in ev) / 200
        conf = float(np.mean([e["write_conf"] for e in ev]))
        row = {"seed": seed, "read_acc": round(read_acc, 4), "write_acc": round(write_acc, 4),
               "write_conf_mean": round(conf, 5),
               "fast_norm": round(float(model.fast.norm()), 6), "slow_norm": round(float(model.slow.norm()), 6),
               "params": sum(p.numel() for p in model.parameters()),
               "train_loss_first": round(losses[0], 4), "train_loss_last": round(losses[-1], 4)}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_dynamic_readwrite_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    # writeback + reload on seed1
    model = DynamicFieldReadWriteModel(d=48)
    sd_path = os.path.join(HERE, "field_dynamic_readwrite_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261280)
    done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng)
        if e["write_conf"] < 0.90:
            continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ks = e["meta"]["keys"]; vs = e["meta"]["vals"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY); fld.append("xiangyuan", "query_key", ks[ni])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == OFF + vs[ni]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_dynamic_readwrite_field.json")); saved = True
    # exact state reload check (fast/slow included)
    model2 = DynamicFieldReadWriteModel(d=48)
    model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_dynamic_readwrite_field.json"}
    res["reload_exact"] = reload_exact
    res["state_dict_has_fast_slow"] = bool("fast" in model.state_dict() and "slow" in model.state_dict())
    read = [r["read_acc"] for r in res["runs"]]; write = [r["write_acc"] for r in res["runs"]]
    res["mean_read_acc"] = round(float(np.mean(read)), 4); res["mean_write_acc"] = round(float(np.mean(write)), 4)
    res["passed"] = bool(np.mean(read) >= .90 and min(read) >= .80 and np.mean(write) >= .90 and min(write) >= .80)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v2 read/write heads + fast/slow dynamic synapses trained together on ONE flat field; "
                   "fast updated online each step, slow replay every 100 steps; toy only, not full T2/T3/T4/T5, "
                   "no page table/captions/teacher; no release.")
    open(os.path.join(HERE, "field_dynamic_readwrite_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
