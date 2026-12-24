# -*- coding: utf-8 -*-
"""Pre-registered v15: mixed real video->audio and real grapheme->phonology
pairs in ONE flat field; general masked read + fast/slow; toy only; no release."""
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

SEEDS = [20262101, 20262102, 20262103]
VIDEO_MID = MODALITY_IDS["video"]; TEXT_MID = MODALITY_IDS["text"]
AUDIO_MID = MODALITY_IDS["audio"]; XY_MID = MODALITY_IDS["xiangyuan"]


class MixedDynamicReadModel(DynamicGeneralReadModel):
    def forward(self, token_ids, modality_ids):
        H = self.hidden(token_ids, modality_ids)
        B, L, _ = H.shape
        q = self.q_proj(H[:, -1])
        K = self.k_proj(H[:, :-1]); V = self.v_proj(H[:, 1:])
        pos = torch.arange(L - 1, device=H.device).unsqueeze(0)
        mods = modality_ids[:, :-1]
        is_key = ((mods == VIDEO_MID) | (mods == TEXT_MID)) & (pos < (L - 2))
        scores = torch.einsum("bd,bkd->bk", q, K) / (self.d ** 0.5)
        scores = scores.masked_fill(~is_key, -1e9)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, V)
        return self.read_head(r), self.write_head(r), attn


def main():
    torch.set_num_threads(4); t0 = time.time()
    v12_pairs, audio_metrics = load_pairs_k32()
    lang_pairs, initials, missing, n_init = load_lang_pairs()
    # unique video by code
    by_v = {}
    for p in v12_pairs:
        by_v.setdefault(p["video_code"], []).append(p)
    vcodes = list(by_v.keys())
    res = {"prereg": "field_v15_preregistration.md", "seeds": SEEDS,
           "video_codes": len(vcodes), "lang_pairs": len(lang_pairs),
           "lang_initials": len(initials), "audio_codebook": audio_metrics,
           "steps": 800, "batch": 32, "eval_n": 200,
           "criterion": "read/write mean >= .80 and every seed >= .70; no NaN",
           "runs": [], "passed": False}
    eval_rng = np.random.default_rng(20262100)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = MixedDynamicReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(800):
            # build 2 video pairs + 2 lang pairs
            x_rows = []; m_rows = []; y_rows = []
            for _ in range(32):
                vc = rng.choice(vcodes, 2, replace=False).tolist()
                vps = [by_v[v][int(rng.integers(0, len(by_v[v])))] for v in vc]
                li = rng.choice(len(lang_pairs), 2, replace=False).tolist()
                lps = [lang_pairs[i] for i in li]
                items = [((VIDEO_OFF + p["video_code"], p["video_code"]), (AUDIO_OFF + p["audio_code"], 0), "v") for p in vps]
                items += [((p["key_code"], p["key_code"]), (p["value_token"], 1), "l") for p in lps]
                qi = int(rng.integers(0, 4))
                seq, mods = [], []
                for (kt, kc), (vt, typ), typ2 in items:
                    seq += [kt, vt]
                    mods += [VIDEO_MID if typ2 == "v" else TEXT_MID,
                             AUDIO_MID if typ == 0 else XY_MID]
                seq.append(QUERY); mods.append(TEXT_MID)
                seq.append(items[qi][0][0]); mods.append(VIDEO_MID if items[qi][2] == "v" else TEXT_MID)
                x_rows.append(seq); m_rows.append(mods); y_rows.append(items[qi][1][0])
            x = torch.tensor(x_rows); m = torch.tensor(m_rows); y = torch.tensor(y_rows)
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
        # fixed 200 mixed episodes
        correct_r = correct_w = 0; confs = []
        for _ in range(200):
            vc = eval_rng.choice(vcodes, 2, replace=False).tolist()
            vps = [by_v[v][int(eval_rng.integers(0, len(by_v[v])))] for v in vc]
            li = eval_rng.choice(len(lang_pairs), 2, replace=False).tolist()
            lps = [lang_pairs[i] for i in li]
            items = [((VIDEO_OFF + p["video_code"], p["video_code"]), (AUDIO_OFF + p["audio_code"], 0), "v") for p in vps]
            items += [((p["key_code"], p["key_code"]), (p["value_token"], 1), "l") for p in lps]
            qi = int(eval_rng.integers(0, 4)); seq, mods = [], []
            for (kt, kc), (vt, typ), typ2 in items:
                seq += [kt, vt]
                mods += [VIDEO_MID if typ2 == "v" else TEXT_MID, AUDIO_MID if typ == 0 else XY_MID]
            seq.append(QUERY); mods.append(TEXT_MID)
            seq.append(items[qi][0][0]); mods.append(VIDEO_MID if items[qi][2] == "v" else TEXT_MID)
            with torch.no_grad():
                rl, wl, _ = model(torch.tensor(seq).unsqueeze(0), torch.tensor(mods).unsqueeze(0))
                correct_r += int(int(rl[0].argmax()) == items[qi][1][0])
                correct_w += int(int(wl[0].argmax()) == items[qi][1][0])
                confs.append(float(F.softmax(wl, dim=-1).max()))
        row = {"seed": seed, "nan": nan, "params": sum(p.numel() for p in model.parameters()),
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "read_acc": round(correct_r / 200, 4), "write_acc": round(correct_w / 200, 4),
               "conf": round(float(np.mean(confs)), 5),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_v15_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback / reload on seed1
    model = MixedDynamicReadModel(d=48)
    sd_path = os.path.join(HERE, "field_v15_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20262110); done = next_ok = 0; saved = False
    for _ in range(40):
        vc = wb_rng.choice(vcodes, 2, replace=False).tolist()
        vps = [by_v[v][int(wb_rng.integers(0, len(by_v[v])))] for v in vc]
        li = wb_rng.choice(len(lang_pairs), 2, replace=False).tolist()
        lps = [lang_pairs[i] for i in li]
        items = [{"kt": VIDEO_OFF + p["video_code"], "vt": AUDIO_OFF + p["audio_code"], "km": VIDEO_MID, "vm": AUDIO_MID, "typ": "v"} for p in vps]
        items += [{"kt": p["key_code"], "vt": p["value_token"], "km": TEXT_MID, "vm": XY_MID, "typ": "l"} for p in lps]
        qi = int(wb_rng.integers(0, 4)); seq, mods = [], []
        for it in items:
            seq += [it["kt"], it["vt"]]; mods += [it["km"], it["vm"]]
        seq.append(QUERY); mods.append(TEXT_MID); seq.append(items[qi]["kt"]); mods.append(items[qi]["km"])
        x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
        with torch.no_grad():
            rl, wl, _ = model(x, m)
            wp = int(wl[0].argmax()); conf = float(F.softmax(wl, dim=-1).max())
        if conf < 0.90: continue
        fld = field_from_arrays(seq, mods)
        tid = wp; fld.append(MODALITIES[tid // STRIDE], "writeback", tid % STRIDE)
        ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY); fld.append("text" if items[ni]["km"] == TEXT_MID else "video",
                                                       "query_key", int(items[ni]["kt"]) % STRIDE)
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl2, wl2, _ = model(tok, mod)
            next_pred = int(rl2[0].argmax())
        next_ok += int(next_pred == items[ni]["vt"]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_v15_field.json")); saved = True
    model2 = MixedDynamicReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v15_field.json"}
    res["reload_exact"] = reload_exact
    res["mean_read"] = round(float(np.mean([r["read_acc"] for r in res["runs"]])), 4)
    res["mean_write"] = round(float(np.mean([r["write_acc"] for r in res["runs"]])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(res["mean_read"] >= .80 and min(r["read_acc"] for r in res["runs"]) >= .70 and
                         res["mean_write"] >= .80 and min(r["write_acc"] for r in res["runs"]) >= .70 and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v15 mixed real video->audio + real grapheme->phonology pairs in ONE flat field; 4-pair toy; "
                   "general masked read + fast/slow; text keys are encoded IDs; no caption/teacher/page table; no release.")
    open(os.path.join(HERE, "field_v15_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
