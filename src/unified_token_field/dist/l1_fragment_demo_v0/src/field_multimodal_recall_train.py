# -*- coding: utf-8 -*-
"""Pre-registered v4: image-codebook key -> audio-codebook value cross-modal
paired recall on ONE flat field. No caption/teacher/page table; toy only."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE
from field_readwrite_train import FieldReadWriteModel

SEEDS = [20261291, 20261292, 20261293]
IMG = OFFSET["image"]; AUD = OFFSET["audio"]; QUERY = 63
TEXT_MID = MODALITY_IDS["text"]; IMG_MID = MODALITY_IDS["image"]; AUD_MID = MODALITY_IDS["audio"]


def make_episode(rng):
    ks = rng.choice(list(range(16)), 4, replace=False).tolist()   # image codebook codes
    vs = rng.integers(0, 16, 4).tolist()                         # audio codebook codes
    qi = int(rng.integers(0, 4))
    seq, mods = [], []
    for k, v in zip(ks, vs):
        seq += [IMG + k, AUD + v]; mods += [IMG_MID, AUD_MID]
    seq.append(QUERY); mods.append(TEXT_MID)
    seq.append(IMG + ks[qi]); mods.append(IMG_MID)
    return seq, mods, AUD + vs[qi], {"keys": ks, "vals": vs, "qi": qi}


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
    from field import UnifiedTokenField, FieldToken
    fld = UnifiedTokenField()
    for i, (tid, mid) in enumerate(zip(seq, mods)):
        fld.tokens.append(FieldToken(int(tid), MODALITIES[mid], int(mid), "field", int(tid) % STRIDE, i))
    fld.assert_unified(); return fld


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_multimodal_preregistration.md", "seeds": SEEDS, "steps": 800,
           "batch": 32, "eval_n": 200, "random_baseline": 1 / 16,
           "criterion": "read/write mean >= .80 and every seed >= .70",
           "task": "image k-means codebook token key -> audio k-means codebook token value; same flat field; no caption",
           "v2_preserved": "field_readwrite_results.json", "runs": []}
    t0 = time.time(); eval_rng = np.random.default_rng(20261290)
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
        torch.save(model.state_dict(), os.path.join(HERE, "field_multimodal_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    # writeback / next-turn on seed1
    model = FieldReadWriteModel(d=48); model.load_state_dict(torch.load(
        os.path.join(HERE, "field_multimodal_seed%d.pt" % SEEDS[0]), map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261300); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng)
        if e["write_conf"] < 0.90: continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ks = e["meta"]["keys"]; vs = e["meta"]["vals"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY); fld.append("image", "query_key", ks[ni])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == AUD + vs[ni]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_multimodal_field.json")); saved = True
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_multimodal_field.json"}
    read = [r["read_acc"] for r in res["runs"]]; write = [r["write_acc"] for r in res["runs"]]
    res["mean_read_acc"] = round(float(np.mean(read)), 4); res["mean_write_acc"] = round(float(np.mean(write)), 4)
    res["passed"] = bool(np.mean(read) >= .80 and min(read) >= .70 and np.mean(write) >= .80 and min(write) >= .70)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("Cross-modal image-codebook -> audio-codebook recall in ONE flat field; synthetic raw k-means codebook tokens; "
                   "no caption/teacher/page table; toy only; not full T2/T3/T4/T5/architecture/capability/vehicle; no release.")
    open(os.path.join(HERE, "field_multimodal_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
