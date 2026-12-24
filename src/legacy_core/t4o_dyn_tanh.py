# -*- coding: utf-8 -*-
"""T4o: T4h with tanh dynamic-neuron activation (not ReLU). Same 4-phase
A/B/C/D mapping, H0=32, grow 2/prune 1, no HMAX, 2000 steps. 3 seeds.
Operator ablation; NOT full T4/T3/T5/6.8M."""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, POOLS, eval_ph

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4o_dyn_tanh_results.json")
SEEDS = [20261401, 20261402, 20261403]
T2_SEEDS = [20261411, 20261412, 20261413]
H0, HMIN, GROW_N, PRUNE_N = 32, 16, 2, 1
GROW_ERR, PRUNE_ERR = 2.0, 1.6


class T3ADynCar(T3AFactHiddenCar):
    def __init__(self):
        super().__init__()
        d = self.d
        self.dyn_in = nn.Parameter(torch.randn(H0, d) * 0.02)
        self.dyn_out = nn.Parameter(torch.randn(d, H0) * 0.02)
        self.register_buffer("dyn_active", torch.ones(H0, dtype=torch.bool))
        self.register_buffer("dyn_usage", torch.zeros(H0))
        self.register_buffer("dyn_step", torch.zeros(1, dtype=torch.long))
        self.grow_events = 0; self.prune_events = 0; self.param_version = 0

    def backbone_h(self, input_ids, type_ids, pos_ids=None, type_zero=False):
        h = super().backbone_h(input_ids, type_ids, pos_ids, type_zero=type_zero)
        pre = h @ self.dyn_in.t()
        act = torch.tanh(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        return h + (act @ self.dyn_out.t())

    def plastic_update(self, err, step):
        if not self.training:
            return
        self.dyn_step += 1
        active = int(self.dyn_active.sum().item())
        if err > GROW_ERR and step % 10 == 0:
            with torch.no_grad():
                ni = torch.randn(GROW_N, self.d, device=self.dyn_in.device) * 0.02
                no = torch.randn(self.d, GROW_N, device=self.dyn_out.device) * 0.02
                self.dyn_in = nn.Parameter(torch.cat([self.dyn_in.detach(), ni], 0))
                self.dyn_out = nn.Parameter(torch.cat([self.dyn_out.detach(), no], 1))
                self.dyn_active = torch.cat([self.dyn_active, torch.ones(GROW_N, dtype=torch.bool, device=self.dyn_active.device)])
                self.dyn_usage = torch.cat([self.dyn_usage, torch.zeros(GROW_N, device=self.dyn_usage.device)])
            self.grow_events += GROW_N; self.param_version += 1
        if err < PRUNE_ERR and active > HMIN and step % 100 == 0:
            idx = self.dyn_active.nonzero(as_tuple=False).flatten()
            if idx.numel() > HMIN:
                with torch.no_grad():
                    take = idx[torch.argsort(self.dyn_usage[idx])[:PRUNE_N]]
                    self.dyn_active[take] = False
                self.prune_events += int(take.numel())


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4h dynamic neuron grow/prune smoke on T3a 353k + 4-phase A/B/C/D mapping (2000 steps no slow replay); 3 seeds; NOT full T4/T3/T5/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        mapping = make_mapping(seed)
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3ADynCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        seen_version = model.param_version
        for step in range(1, 2001):
            ph = ("A", "B", "C", "D")[(step - 1) // 500]
            ep = build_ep(cards, (step + seed) % 200, ph, seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.plastic_update(float(out["query_loss"].detach()), step)
            if model.param_version != seen_version:
                opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
                seen_version = model.param_version
        acc = {ph: eval_ph(model, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
        row = {"seed": seed, "t2_seed": t2seed, "acc": acc,
               "active_neurons": int(model.dyn_active.sum()),
               "total_neurons_bank": int(model.dyn_in.shape[0]),
               "grow_events": model.grow_events, "prune_events": model.prune_events,
               "param_version": model.param_version,
               "state_has_dyn": all(k in model.state_dict() for k in ("dyn_in", "dyn_out", "dyn_active", "dyn_usage")),
               "params": sum(p.numel() for p in model.parameters())}
        res["runs"].append(row)
        print("SEED", seed, "acc", acc, "active", row["active_neurons"], "bank", row["total_neurons_bank"],
              "grow", row["grow_events"], "prune", row["prune_events"], "state", row["state_has_dyn"], flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["any_grow_or_prune"] = any(r["grow_events"] > 0 or r["prune_events"] > 0 for r in res["runs"])
    res["all_dyn_state"] = all(r["state_has_dyn"] for r in res["runs"])
    res["passed"] = bool(res["any_grow_or_prune"] and res["all_dyn_state"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "any_grow_or_prune": res["any_grow_or_prune"],
                                "all_dyn_state": res["all_dyn_state"], "passed": res["passed"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
