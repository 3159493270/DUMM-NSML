# -*- coding: utf-8 -*-
"""Pre-registered v5: image/graphic/video native key tokens -> audio codebook
value tokens in ONE flat field. No caption/teacher/page table; toy only."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import (VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE,
                   UnifiedTokenField, FieldToken)
from field_readwrite_train import FieldReadWriteModel

SEEDS = [20261301, 20261302, 20261303]
AUD = OFFSET["audio"]; QUERY = 63
TEXT_MID = MODALITY_IDS["text"]
# key pool: image/graphic/video, 8 codes each
KEY_POOL = []
for name in ("image", "graphic", "video"):
    off = OFFSET[name]; mid = MODALITY_IDS[name]
    for c in range(8):
        KEY_POOL.append((name, mid, c, off + c))


def make_episode(rng):
    idx = rng.choice(len(KEY_POOL), 4, replace=False).tolist()
    keys = [KEY_POOL[i] for i in idx]
    vs = rng.integers(0, 16, 4).tolist()
    qi = int(rng.integers(0, 4))
    seq, mods = [], []
    for k, v in zip(keys, vs):
        seq += [k[3], AUD + v]; mods += [k[1], MODALITY_IDS["audio"]]
    seq.append(QUERY); mods.append(TEXT_MID)
    seq.append(keys[qi][3]); mods.append(keys[qi][1])
    return seq, mods, AUD + vs[qi], {"keys": keys, "vals": vs, "qi": qi}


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
            "read_ok": bool(r == target), "write_ok": bool(w == target), "attn": attn[0].tolist()}


def field_from_arrays(seq, mods):
    fld = UnifiedTokenField()
    for i, (tid, mid) in enumerate(zip(seq, mods)):
        fld.tokens.append(FieldToken(int(tid), MODALITIES[mid], int(mid), "field", int(tid) % STRIDE, i))
    fld.assert_unified(); return fld


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_multimodal_v5_preregistration.md", "seeds": SEEDS, "steps": 800,
           "batch": 32, "eval_n": 200, "random_baseline": 1 / 16,
           "criterion": "read/write mean >= .80 and every seed >= .70",
           "task": "image/graphic/video native key tokens -> audio codebook value tokens in ONE flat field; no caption",
           "v4_preserved": "field_multimodal_results.json", "runs": []}
    t0 = time.time(); eval_rng = np.random.default_rng(20261300)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldReadWriteModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []
        for step in range(800):
            x, m, y = make_batch(rng, 32)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        model.eval()
        ev = [eval_episode(model, eval_rng) for _ in range(200)]
        read_acc = sum(e["read_ok"] for e in ev) / 200
        write_acc = sum(e["write_ok"] for e in ev) / 200
        conf = float(np.mean([e["write_conf"] for e in ev]))
        row = {"seed": seed, "read_acc": round(read_acc, 4), "write_acc": round(write_acc, 4),
               "write_conf_mean": round(conf, 5),
               "params": sum(p.numel() for p in model.parameters()),
               "train_loss_first": round(losses[0], 4), "train_loss_last": round(losses[-1], 4)}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_multimodal_v5_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    # writeback / next-turn on seed1
    model = FieldReadWriteModel(d=48); model.load_state_dict(torch.load(
        os.path.join(HERE, "field_multimodal_v5_seed%d.pt" % SEEDS[0]), map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261310); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng)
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
            fld.save(os.path.join(HERE, "field_multimodal_v5_field.json")); saved = True
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_multimodal_v5_field.json"}
    read = [r["read_acc"] for r in res["runs"]]; write = [r["write_acc"] for r in res["runs"]]
    res["mean_read_acc"] = round(float(np.mean(read)), 4); res["mean_write_acc"] = round(float(np.mean(write)), 4)
    res["passed"] = bool(np.mean(read) >= .80 and min(read) >= .70 and np.mean(write) >= .80 and min(write) >= .70)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v5 image/graphic/video native key tokens -> audio codebook value tokens in ONE flat field; "
                   "synthetic codebooks/commands, 4-pair toy; no caption/teacher/page table; no release.")
    open(os.path.join(HERE, "field_multimodal_v5_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
