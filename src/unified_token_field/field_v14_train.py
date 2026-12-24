# -*- coding: utf-8 -*-
"""Pre-registered v14: real dictionary grapheme seed -> real pinyin initial
phoneme atom, read/write in one flat field; language key tokens are encoded
IDs (0..N-1), not raw Unicode; toy only; no release."""
import gzip, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE
from field_v8_train import DynamicGeneralReadModel
from field_general_read_train import field_from_arrays
from field_real_av_train import QUERY  # text byte '?' 63

ATOM = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
LF = os.path.join(ATOM, "language_feed_v0")
sys.path.insert(0, LF)
from build_phonology import parse_syllable

SEEDS = [20262001, 20262002, 20262003]
TEXT_MID = MODALITY_IDS["text"]
XY = OFFSET["xiangyuan"]


class LanguageDynamicReadModel(DynamicGeneralReadModel):
    def forward(self, token_ids, modality_ids):
        H = self.hidden(token_ids, modality_ids)
        B, L, _ = H.shape
        q = self.q_proj(H[:, -1])
        K = self.k_proj(H[:, :-1]); V = self.v_proj(H[:, 1:])
        pos = torch.arange(L - 1, device=H.device).unsqueeze(0)
        is_key = (modality_ids[:, :-1] == TEXT_MID) & (pos < (L - 2))
        scores = torch.einsum("bd,bkd->bk", q, K) / (self.d ** 0.5)
        scores = scores.masked_fill(~is_key, -1e9)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, V)
        return self.read_head(r), self.write_head(r), attn


def load_pairs():
    # atom offsets in atom_field_v4: math68 + math_ext30 + language30 + multimodal20 = 148
    base = 148
    xiang = [json.loads(l) for l in open(os.path.join(LF, "language_phonology_atoms.jsonl"), encoding="utf-8") if l.strip()]
    initials = [(i, a["name"]) for i, a in enumerate(xiang) if a["kind"] == "phoneme" and a["id"].startswith("lang.phoneme.initial.")]
    init_tok = {name: XY + base + i for i, name in initials}
    chars = []
    for line in open(os.path.join(ATOM, "language_atoms.jsonl"), encoding="utf-8"):
        if line.strip():
            a = json.loads(line)
            if a.get("kind") == "grapheme": chars.append(a["name"])
    # first CEDICT entry for each grapheme
    pinyin = {}
    with gzip.open(os.path.join(LF, "cedict_entries.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            s = e["simplified"]
            if s in chars and s not in pinyin:
                pinyin[s] = e["pinyin"].split()[0]
            if len(pinyin) == len(chars): break
    pairs = []; missing = []
    for code, ch in enumerate(chars):
        py = pinyin.get(ch)
        p = parse_syllable(py) if py else None
        if p is None or p[0] not in init_tok:
            missing.append(ch); continue
        pairs.append({"char": ch, "key_code": code, "value_token": init_tok[p[0]],
                      "initial": p[0], "pinyin": py})
    return pairs, sorted(set(p["initial"] for p in pairs)), missing, len(initials)


def make_episode(rng, pairs):
    keys = rng.choice(len(pairs), 4, replace=False).tolist()
    chosen = [pairs[i] for i in keys]
    qi = int(rng.integers(0, 4))
    seq, mods = [], []
    for p in chosen:
        seq += [p["key_code"], p["value_token"]]
        mods += [TEXT_MID, MODALITY_IDS["xiangyuan"]]
    seq.append(QUERY); mods.append(TEXT_MID)
    seq.append(chosen[qi]["key_code"]); mods.append(TEXT_MID)
    return seq, mods, chosen[qi]["value_token"], {"pairs": chosen, "qi": qi}


def make_batch(rng, pairs, n=32):
    rows = [make_episode(rng, pairs) for _ in range(n)]
    return (torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
            torch.tensor([r[2] for r in rows]))


def eval_episode(model, rng, pairs):
    seq, mods, target, meta = make_episode(rng, pairs)
    x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
    with torch.no_grad():
        rl, wl, _ = model(x, m)
        r = int(rl.argmax(-1).item()); w = int(wl.argmax(-1).item())
        conf = float(F.softmax(wl, dim=-1).max())
    return {"seq": seq, "mods": mods, "target": target, "meta": meta,
            "read_ok": r == target, "write_ok": w == target, "write_pred": w, "write_conf": conf}


def main():
    torch.set_num_threads(4); t0 = time.time()
    pairs, initials, missing, n_initials = load_pairs()
    res = {"prereg": "field_v14_preregistration.md", "seeds": SEEDS,
           "grapheme_seeds": len(pairs) + len(missing), "usable_pairs": len(pairs),
           "missing_chars": missing, "distinct_initials": len(initials),
           "initial_phoneme_atoms": n_initials, "random_baseline": round(1 / max(1, len(initials)), 5),
           "steps": 800, "batch": 32, "eval_n": 200,
           "criterion": "read/write mean >= .80 and every seed >= .70; no NaN",
           "runs": [], "passed": False}
    if len(pairs) < 4:
        res["error"] = "not enough usable grapheme pairs"; open(os.path.join(HERE, "field_v14_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1)); print("RESULT", res); return
    eval_rng = np.random.default_rng(20262000)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = LanguageDynamicReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(800):
            x, m, y = make_batch(rng, pairs, 32)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            if not torch.isfinite(loss): nan = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.fast_update(x, m, decay=.99, lr=.005)
            if step % 100 == 99: model.slow_replay(x, m, replay_lr=.005)
            losses.append(float(loss.item()))
        if not nan: model.slow_replay(x, m, replay_lr=.005)
        model.eval()
        ev = [eval_episode(model, eval_rng, pairs) for _ in range(200)]
        row = {"seed": seed, "nan": nan, "params": sum(p.numel() for p in model.parameters()),
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "read_acc": round(sum(e["read_ok"] for e in ev) / 200, 4),
               "write_acc": round(sum(e["write_ok"] for e in ev) / 200, 4),
               "conf": round(float(np.mean([e["write_conf"] for e in ev])), 5),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_v14_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback / reload on seed1
    model = LanguageDynamicReadModel(d=48)
    sd_path = os.path.join(HERE, "field_v14_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20262010); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng, pairs)
        if e["write_conf"] < 0.90: continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ps = e["meta"]["pairs"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY)
        fld.append("text", "query_key", ps[ni]["key_code"])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == ps[ni]["value_token"]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_v14_field.json")); saved = True
    model2 = LanguageDynamicReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v14_field.json"}
    res["reload_exact"] = reload_exact
    res["mean_read"] = round(float(np.mean([r["read_acc"] for r in res["runs"]])), 4)
    res["mean_write"] = round(float(np.mean([r["write_acc"] for r in res["runs"]])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(res["mean_read"] >= .80 and min(r["read_acc"] for r in res["runs"]) >= .70 and
                         res["mean_write"] >= .80 and min(r["write_acc"] for r in res["runs"]) >= .70 and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v14 real dictionary grapheme seeds -> pinyin initial phoneme atoms; key tokens are encoded text IDs; "
                   "general masked read + fast/slow; toy only; not full T2/T3/T4/T5/language understanding/capability; no release.")
    open(os.path.join(HERE, "field_v14_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
