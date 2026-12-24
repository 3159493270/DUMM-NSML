# -*- coding: utf-8 -*-
"""Pre-registered v3.1: stable normalized fast/slow dynamic synapses + v2 read/write.
v3 NaN failure preserved separately; toy only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import field_dynamic_readwrite_train as v3
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE

SEEDS = [20261271, 20261272, 20261273]
OFF = OFFSET["xiangyuan"]; QUERY = 63


class StableDynamicModel(v3.DynamicFieldReadWriteModel):
    @staticmethod
    def _unit(h):
        return h / (h.norm() + 1e-8)

    def fast_update(self, token_ids, modality_ids, decay=0.99, lr=0.005):
        with torch.no_grad():
            h = self._unit(self.hidden(token_ids, modality_ids)[:, -1].detach()[0])
            self.fast.mul_(decay).add_(torch.outer(h, h), alpha=lr)
            n = float(self.fast.norm())
            if n > 1.0: self.fast.mul_(1.0 / n)
            return n

    def slow_replay(self, token_ids, modality_ids, replay_lr=0.005):
        with torch.no_grad():
            h = self._unit(self.hidden(token_ids, modality_ids)[:, -1].detach()[0])
            self.slow.mul_(1.0 - replay_lr).add_(torch.outer(h, h), alpha=replay_lr)
            n = float(self.slow.norm())
            if n > 1.0: self.slow.mul_(1.0 / n)
            return n


def main():
    torch.set_num_threads(4)
    res = {"prereg": "field_dynamic_readwrite_v31_preregistration.md",
           "seeds": SEEDS, "steps": 800, "batch": 32, "eval_n": 200, "random_baseline": 0.125,
           "criterion": "read/write mean >= .90 and every seed >= .80; finite check",
           "v3_negative_preserved": {"file": "field_dynamic_readwrite_results.json",
                                      "note": "v3 fast/slow NaN; read/write 0; passed false"},
           "v2_preserved": {"file": "field_readwrite_results.json", "read": 1.0, "write": 1.0},
           "runs": []}
    t0 = time.time(); eval_rng = np.random.default_rng(20261290)
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = StableDynamicModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        losses = []; nan_seen = False
        for step in range(800):
            x, m, y = v3.make_batch(rng, 32)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            if not torch.isfinite(loss):
                nan_seen = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.fast_update(x, m, decay=.99, lr=.005)
            if step % 100 == 99:
                model.slow_replay(x, m, replay_lr=.005)
            losses.append(float(loss.item()))
        if not nan_seen:
            model.slow_replay(x, m, replay_lr=.005)
        model.eval()
        ev = [v3.eval_episode(model, eval_rng) for _ in range(200)]
        read_acc = sum(e["read_ok"] for e in ev) / 200 if ev else 0.0
        write_acc = sum(e["write_ok"] for e in ev) / 200 if ev else 0.0
        conf = float(np.mean([e["write_conf"] for e in ev])) if ev else float("nan")
        row = {"seed": seed, "read_acc": round(read_acc, 4), "write_acc": round(write_acc, 4),
               "write_conf_mean": round(conf, 5) if conf == conf else None,
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6),
               "nan_seen": nan_seen, "steps_completed": len(losses),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None,
               "params": sum(p.numel() for p in model.parameters())}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_dynamic_readwrite_v31_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    # writeback / reload on seed1 (if finite)
    model = StableDynamicModel(d=48)
    sd_path = os.path.join(HERE, "field_dynamic_readwrite_v31_seed%d.pt" % SEEDS[0])
    model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); model.eval()
    wb_rng = np.random.default_rng(20261300); done = next_ok = 0; saved = False
    for _ in range(40):
        e = v3.eval_episode(model, wb_rng)
        if not (e["write_conf"] >= 0.90): continue
        fld = v3.field_from_arrays(e["seq"], e["mods"])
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
            fld.save(os.path.join(HERE, "field_dynamic_readwrite_v31_field.json")); saved = True
    model2 = StableDynamicModel(d=48); model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(model.fast, model2.fast) and torch.equal(model.slow, model2.slow) and
                        all(torch.equal(model.state_dict()[k], model2.state_dict()[k]) for k in model.state_dict()))
    res["writeback"] = {"episodes_tested": 40, "written": done, "next_turn_correct": next_ok,
                        "next_turn_acc": round(next_ok / done, 4) if done else None,
                        "threshold": 0.90, "field_saved": "field_dynamic_readwrite_v31_field.json"}
    res["reload_exact"] = reload_exact
    read = [r["read_acc"] for r in res["runs"]]; write = [r["write_acc"] for r in res["runs"]]
    finite = all(not r["nan_seen"] and r["fast_norm"] == r["fast_norm"] and r["slow_norm"] == r["slow_norm"] for r in res["runs"])
    res["mean_read_acc"] = round(float(np.mean(read)), 4); res["mean_write_acc"] = round(float(np.mean(write)), 4)
    res["passed"] = bool(np.mean(read) >= .90 and min(read) >= .80 and np.mean(write) >= .90 and min(write) >= .80 and finite)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v3.1 normalized fast/slow Hebbian (unit h, matrix norm <=1) + v2 read/write on ONE flat field; "
                   "toy only; v3 NaN failure preserved; no page table/captions/teacher; no release.")
    open(os.path.join(HERE, "field_dynamic_readwrite_v31_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
