# -*- coding: utf-8 -*-
"""Pre-registered v15.1: include second-turn writeback sequences in training;
first-turn + second-turn mixed real video/audio + grapheme/phonology; toy only."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE
from field_v8_train import DynamicGeneralReadModel
from field_general_read_train import field_from_arrays
from field_real_av_train import VIDEO_OFF, AUDIO_OFF, QUERY
from field_v12_train import load_pairs_k32
from field_v14_train import load_pairs as load_lang_pairs

SEEDS = [20262201, 20262202, 20262203]
VIDEO_MID = MODALITY_IDS["video"]; TEXT_MID = MODALITY_IDS["text"]
AUDIO_MID = MODALITY_IDS["audio"]; XY_MID = MODALITY_IDS["xiangyuan"]


class MixedWritebackReadModel(DynamicGeneralReadModel):
    def forward(self, token_ids, modality_ids):
        H = self.hidden(token_ids, modality_ids)
        B, L, _ = H.shape
        q = self.q_proj(H[:, -1])
        K = self.k_proj(H[:, :-1]); V = self.v_proj(H[:, 1:])
        pos = torch.arange(L - 1, device=H.device).unsqueeze(0)
        mods = modality_ids[:, :-1]
        marker = (token_ids[:, :-1] == QUERY)
        first_pos = torch.where(marker.any(dim=1), marker.float().argmax(dim=1),
                                torch.full((B,), L - 1, device=H.device))
        is_key = ((mods == VIDEO_MID) | (mods == TEXT_MID)) & (pos < first_pos.unsqueeze(1))
        scores = torch.einsum("bd,bkd->bk", q, K) / (self.d ** 0.5)
        scores = scores.masked_fill(~is_key, -1e9)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, V)
        return self.read_head(r), self.write_head(r), attn


def build_data():
    v12_df, audio_metrics = load_pairs_k32()
    lang, initials, missing, n_init = load_lang_pairs()
    by_v = {}
    for p in v12_df:
        by_v.setdefault(p["video_code"], []).append(p)
    return by_v, list(by_v.keys()), lang, initials, audio_metrics


def make_items(rng, by_v, vcodes, lang):
    vc = rng.choice(vcodes, 2, replace=False).tolist()
    vps = [by_v[v][int(rng.integers(0, len(by_v[v])))] for v in vc]
    li = rng.choice(len(lang), 2, replace=False).tolist()
    lps = [lang[i] for i in li]
    items = [{"kt": VIDEO_OFF + p["video_code"], "vt": AUDIO_OFF + p["audio_code"],
              "km": VIDEO_MID, "vm": AUDIO_MID, "typ": "v"} for p in vps]
    items += [{"kt": p["key_code"], "vt": p["value_token"],
               "km": TEXT_MID, "vm": XY_MID, "typ": "l"} for p in lps]
    return items


def make_seq(items, qi, second=False):
    seq, mods = [], []
    for it in items:
        seq += [it["kt"], it["vt"]]; mods += [it["km"], it["vm"]]
    seq.append(QUERY); mods.append(TEXT_MID); seq.append(items[qi]["kt"]); mods.append(items[qi]["km"])
    if not second:
        return seq, mods, items[qi]["vt"], {"items": items, "qi": qi, "ni": None}
    ni = (qi + 1) % 4
    seq.append(items[qi]["vt"]); mods.append(items[qi]["vm"])
    seq.append(QUERY); mods.append(TEXT_MID); seq.append(items[ni]["kt"]); mods.append(items[ni]["km"])
    return seq, mods, items[ni]["vt"], {"items": items, "qi": qi, "ni": ni}


def make_batch(rng, by_v, vcodes, lang, second, n=32):
    rows = []
    for _ in range(n):
        items = make_items(rng, by_v, vcodes, lang)
        qi = int(rng.integers(0, 4))
        rows.append(make_seq(items, qi, second))
    return (torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
            torch.tensor([r[2] for r in rows]))


def eval_rows(model, rng, by_v, vcodes, lang, second, n=200):
    rows = []
    for _ in range(n):
        items = make_items(rng, by_v, vcodes, lang); qi = int(rng.integers(0, 4))
        rows.append(make_seq(items, qi, second))
    x = torch.tensor([r[0] for r in rows]); m = torch.tensor([r[1] for r in rows]); y = torch.tensor([r[2] for r in rows])
    with torch.no_grad():
        rl, wl, _ = model(x, m)
        r = (rl.argmax(-1) == y); w = (wl.argmax(-1) == y)
        conf = F.softmax(wl, dim=-1).max(-1).values
    return round(float(r.float().mean()), 4), round(float(w.float().mean()), 4), round(float(conf.mean()), 5)


def main():
    torch.set_num_threads(4); t0 = time.time()
    by_v, vcodes, lang, initials, audio_metrics = build_data()
    res = {"prereg": "field_v15_1_preregistration.md", "seeds": SEEDS,
           "video_codes": len(vcodes), "lang_pairs": len(lang), "steps": 800, "batch": 32,
           "random_baseline": round(0.5 / 32 + 0.5 / max(1, len(initials)), 5),
           "criterion": "first and second read/write mean>=.80 and every seed>=.70; writeback next>=.95; no NaN",
           "v15_preserved": "field_v15_results.json", "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = MixedWritebackReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(800):
            second = (step % 2 == 1)
            x, m, y = make_batch(rng, by_v, vcodes, lang, second, 32)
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
        fr, fw, fc = eval_rows(model, np.random.default_rng(20262200), by_v, vcodes, lang, False)
        sr, sw, sc = eval_rows(model, np.random.default_rng(20262200), by_v, vcodes, lang, True)
        row = {"seed": seed, "nan": nan, "params": sum(p.numel() for p in model.parameters()),
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "first_read": fr, "first_write": fw, "first_conf": fc,
               "second_read": sr, "second_write": sw, "second_conf": sc,
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "field_v15_1_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback + reload on seed1
    model = MixedWritebackReadModel(d=48); sd_path = os.path.join(HERE, "field_v15_1_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20262210); done = next_ok = 0; saved = False
    for _ in range(40):
        items = make_items(wb_rng, by_v, vcodes, lang); qi = int(wb_rng.integers(0, 4))
        seq, mods, target, meta = make_seq(items, qi, False)
        x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
        with torch.no_grad():
            rl, wl, _ = model(x, m); wp = int(wl[0].argmax()); conf = float(F.softmax(wl, dim=-1).max())
        if conf < 0.90: continue
        fld = field_from_arrays(seq, mods)
        fld.append(MODALITIES[wp // STRIDE], "writeback", wp % STRIDE)
        ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY)
        fld.append("text" if items[ni]["km"] == TEXT_MID else "video", "query_key", int(items[ni]["kt"]) % STRIDE)
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl2, wl2, _ = model(tok, mod); next_pred = int(rl2[0].argmax())
        next_ok += int(next_pred == items[ni]["vt"]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_v15_1_field.json")); saved = True
    model2 = MixedWritebackReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v15_1_field.json"}
    res["reload_exact"] = reload_exact
    for k in ("first_read", "first_write", "second_read", "second_write"):
        res["mean_" + k] = round(float(np.mean([r[k] for r in res["runs"]])), 4)
        res["min_" + k] = round(float(min(r[k] for r in res["runs"])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(res["mean_first_read"] >= .80 and res["min_first_read"] >= .70 and
                         res["mean_first_write"] >= .80 and res["min_first_write"] >= .70 and
                         res["mean_second_read"] >= .80 and res["min_second_read"] >= .70 and
                         res["mean_second_write"] >= .80 and res["min_second_write"] >= .70 and
                         (res["writeback"]["next_turn_acc"] or 0) >= .95 and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v15.1 trains alternating first-turn and second-turn (writeback) sequences on mixed real "
                   "video/audio + grapheme/phonology pairs; toy only; no caption/teacher/page table; no release.")
    open(os.path.join(HERE, "field_v15_1_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
