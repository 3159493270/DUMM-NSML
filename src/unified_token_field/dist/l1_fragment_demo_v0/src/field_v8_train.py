# -*- coding: utf-8 -*-
"""Pre-registered v8: general masked read + fast/slow dynamic synapses + writeback
+ state_dict. Trained N=4, evaluated N=2/4/6; toy only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE, MODALITIES as MODS
from field_general_read_train import (GeneralReadModel, KEY_MIDS, make_batch, eval_episode,
                                      field_from_arrays, SEEDS as _V7_SEEDS)

SEEDS = [20261601, 20261602, 20261603]
AUD = OFFSET["audio"]; QUERY = 63


class DynamicGeneralReadModel(GeneralReadModel):
    def __init__(self, d=48, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES)):
        super().__init__(d, vocab_size, num_modalities)
        self.register_buffer("fast", torch.zeros(d, d))
        self.register_buffer("slow", torch.zeros(d, d))

    def hidden(self, token_ids, modality_ids):
        H = self.encoder.encode(token_ids, modality_ids)
        return H + torch.matmul(H, self.fast) + torch.matmul(H, self.slow)

    def forward(self, token_ids, modality_ids):
        H = self.hidden(token_ids, modality_ids)
        B, L, _ = H.shape
        q = self.q_proj(H[:, -1])
        K = self.k_proj(H[:, :-1])
        V = self.v_proj(H[:, 1:])
        is_key = torch.isin(modality_ids[:, :-1], torch.tensor(KEY_MIDS, device=modality_ids.device))
        pos = torch.arange(L - 1, device=H.device).unsqueeze(0)
        is_key = is_key & (pos < (L - 2))
        scores = torch.einsum("bd,bkd->bk", q, K) / (self.d ** 0.5)
        scores = scores.masked_fill(~is_key, -1e9)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, V)
        return self.read_head(r), self.write_head(r), attn

    def fast_update(self, token_ids, modality_ids, decay=0.99, lr=0.005):
        with torch.no_grad():
            h = self.hidden(token_ids, modality_ids)[:, -1].detach()[0]
            h = h / (h.norm() + 1e-8)
            self.fast.mul_(decay).add_(torch.outer(h, h), alpha=lr)
            n = float(self.fast.norm())
            if n > 1.0: self.fast.mul_(1.0 / n)
            return n

    def slow_replay(self, token_ids, modality_ids, replay_lr=0.005):
        with torch.no_grad():
            h = self.hidden(token_ids, modality_ids)[:, -1].detach()[0]
            h = h / (h.norm() + 1e-8)
            self.slow.mul_(1.0 - replay_lr).add_(torch.outer(h, h), alpha=replay_lr)
            n = float(self.slow.norm())
            if n > 1.0: self.slow.mul_(1.0 / n)
            return n


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_v8_preregistration.md", "seeds": SEEDS,
           "train_n_pairs": 4, "eval_n_pairs": [2, 4, 6], "steps": 800, "batch": 32,
           "eval_n": 200, "random_baseline": 1 / 16,
           "criterion": "N=4 read/write mean>=.80 and each>=.70; N=2/6 mean>=.60; no NaN",
           "v7_preserved": "field_general_read_results.json", "runs": [], "passed": False}
    t0 = time.time()
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = DynamicGeneralReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(800):
            x, m, y = make_batch(rng, 4, 32)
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
        row = {"seed": seed, "params": sum(p.numel() for p in model.parameters()), "nan": nan,
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        for n in (2, 4, 6):
            erng = np.random.default_rng(20261330 + n)
            ev = [eval_episode(model, erng, n) for _ in range(200)]
            row["read_acc_n%d" % n] = round(sum(e["read_ok"] for e in ev) / 200, 4)
            row["write_acc_n%d" % n] = round(sum(e["write_ok"] for e in ev) / 200, 4)
            row["conf_n%d" % n] = round(float(np.mean([e["write_conf"] for e in ev])), 5)
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_v8_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    # writeback + reload
    model = DynamicGeneralReadModel(d=48)
    sd_path = os.path.join(HERE, "field_v8_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261340); done = next_ok = 0; saved = False
    for _ in range(40):
        e = eval_episode(model, wb_rng, 4)
        if e["write_conf"] < 0.90: continue
        fld = field_from_arrays(e["seq"], e["mods"])
        tid = e["write_pred"]
        fld.append(MODS[tid // STRIDE], "writeback", tid % STRIDE)
        keys = e["meta"]["keys"]; vs = e["meta"]["vals"]; qi = e["meta"]["qi"]; ni = (qi + 1) % 4
        fld.append("text", "byte", QUERY)
        k = keys[ni]; fld.append(k[0], "query_key", k[2])
        tok, mod = fld.to_tensors()
        with torch.no_grad():
            rl, wl, _ = model(tok, mod)
            next_pred = int(rl[0].argmax().item())
        next_ok += int(next_pred == AUD + vs[ni]); done += 1
        if not saved:
            fld.save(os.path.join(HERE, "field_v8_field.json")); saved = True
    model2 = DynamicGeneralReadModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_v8_field.json"}
    res["reload_exact"] = reload_exact
    for n in (2, 4, 6):
        res["mean_read_n%d" % n] = round(float(np.mean([r["read_acc_n%d" % n] for r in res["runs"]])), 4)
        res["mean_write_n%d" % n] = round(float(np.mean([r["write_acc_n%d" % n] for r in res["runs"]])), 4)
    finite = all(not r["nan"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["passed"] = bool(res["mean_read_n4"] >= .80 and min(r["read_acc_n4"] for r in res["runs"]) >= .70 and
                         res["mean_write_n4"] >= .80 and min(r["write_acc_n4"] for r in res["runs"]) >= .70 and
                         res["mean_read_n2"] >= .60 and res["mean_read_n6"] >= .60 and
                         res["mean_write_n2"] >= .60 and res["mean_write_n6"] >= .60 and finite and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v8 general masked read + normalized fast/slow + same-field writeback + state_dict; trained N=4, "
                   "evaluated N=2/4/6; synthetic codebooks/commands; toy only; not full T2/T3/T4/T5/architecture/capability/vehicle; no release.")
    open(os.path.join(HERE, "field_v8_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
