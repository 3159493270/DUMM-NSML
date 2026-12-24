# -*- coding: utf-8 -*-
"""T4s exploratory: T4h dynamic neuron with HARD prune replaced by SOFT gate.
No hard delete: prune multiplies dyn_gate[take] by 0.25; gate stays in state_dict.
1 seed (20261401), same T4h setup; not full T4; no release."""
import json, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = r"G:\DSH RUN\v41_nsml_min\DUMM_submission_20261223\材料包\代码"
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "_coop"))
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, POOLS, eval_ph
from t4h_dyn_neuron import H0, HMIN, GROW_N, PRUNE_N, GROW_ERR, PRUNE_ERR

SEED = int(os.environ.get("T4S_SEED", "20261401"))
T2_SEED = int(os.environ.get("T4S_T2_SEED", "20261411"))
TAG = "" if SEED == 20261401 else f"_{SEED}"
OUT = os.path.join(HERE, f"t4s_soft_dyn_neuron_results{TAG}.json")
GATE_FACTOR = 0.25


class T3ASoftDynCar(T3AFactHiddenCar):
    def __init__(self):
        super().__init__()
        d = self.d
        self.dyn_in = nn.Parameter(torch.randn(H0, d) * 0.02)
        self.dyn_out = nn.Parameter(torch.randn(d, H0) * 0.02)
        self.register_buffer("dyn_gate", torch.ones(H0))
        self.register_buffer("dyn_usage", torch.zeros(H0))
        self.register_buffer("dyn_step", torch.zeros(1, dtype=torch.long))
        self.grow_events = 0
        self.prune_events = 0
        self.soft_prune_events = 0
        self.param_version = 0

    def backbone_h(self, input_ids, type_ids, pos_ids=None, type_zero=False):
        h = super().backbone_h(input_ids, type_ids, pos_ids, type_zero=type_zero)
        pre = h @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_gate
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=(0, 1)) * 0.05)
        return h + (act @ self.dyn_out.t())

    def plastic_update(self, err, step):
        if not self.training:
            return
        self.dyn_step += 1
        if err > GROW_ERR and step % 10 == 0:
            with torch.no_grad():
                ni = torch.randn(GROW_N, self.d, device=self.dyn_in.device) * 0.02
                no = torch.randn(self.d, GROW_N, device=self.dyn_out.device) * 0.02
                self.dyn_in = nn.Parameter(torch.cat([self.dyn_in.detach(), ni], 0))
                self.dyn_out = nn.Parameter(torch.cat([self.dyn_out.detach(), no], 1))
                self.dyn_gate = torch.cat([self.dyn_gate,
                                           torch.ones(GROW_N, device=self.dyn_gate.device)])
                self.dyn_usage = torch.cat([self.dyn_usage,
                                            torch.zeros(GROW_N, device=self.dyn_usage.device)])
            self.grow_events += GROW_N
            self.param_version += 1
        if err < PRUNE_ERR and step % 100 == 0 and self.dyn_gate.numel() > 0:
            with torch.no_grad():
                take = torch.argsort(self.dyn_usage)[:PRUNE_N]
                # soft prune: no structure deletion; gate only
                self.dyn_gate[take] = self.dyn_gate[take] * GATE_FACTOR
            self.prune_events += int(take.numel())
            self.soft_prune_events += int(take.numel())


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    cards = load_v12_train_cards()
    vs, vsha = load_video_cards()
    cards["video_cards"] = vs
    mapping = make_mapping(SEED)
    torch.manual_seed(T2_SEED); random.seed(T2_SEED)
    t2m, _ = train_seed(T2_SEED, 1000, 4, verbose=False)
    kw = t2m.write_head.weight[:128].detach().clone()
    kb = t2m.write_head.bias[:128].detach().clone()
    vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
    vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
    torch.manual_seed(SEED); random.seed(SEED)
    model = T3ASoftDynCar()
    model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
    model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
    seen_version = model.param_version
    for step in range(1, 2001):
        ph = ("A", "B", "C", "D")[(step - 1) // 500]
        ep = build_ep(cards, (step + SEED) % 200, ph, SEED, mapping)
        out = model.run(ep)
        loss = out["query_loss"] + 1.0 * out["write_loss"]
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.plastic_update(float(out["query_loss"].detach()), step)
        if model.param_version != seen_version:
            opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
            seen_version = model.param_version
    acc = {ph: eval_ph(model, cards, SEED, ph, mapping, 20)[0] for ph in POOLS}
    full_gate = model.dyn_gate.clone()
    alive_subset = {}
    for thr in (0.5, 0.9, 0.99):
        with torch.no_grad():
            model.dyn_gate = full_gate * (full_gate >= thr).float()
        accs = {ph: eval_ph(model, cards, SEED, ph, mapping, 20)[0] for ph in POOLS}
        alive_subset[str(thr)] = {
            "alive_units": int((full_gate >= thr).sum()),
            "acc": accs,
        }
    with torch.no_grad():
        model.dyn_gate = full_gate
    row = {
        "seed": SEED, "t2_seed": T2_SEED, "acc": acc,
        "gate_min": float(model.dyn_gate.min()), "gate_mean": float(model.dyn_gate.mean()),
        "bank_size": int(model.dyn_in.shape[0]),
        "grow_events": model.grow_events, "prune_events": model.prune_events,
        "soft_prune_events": model.soft_prune_events,
        "state_has_soft_dyn": all(k in model.state_dict() for k in
                                  ("dyn_in", "dyn_out", "dyn_gate", "dyn_usage")),
        "params": sum(p.numel() for p in model.parameters()),
    }
    res = {"note": "T4s exploratory: T4h hard prune -> soft gate (no structure deletion), 1 seed; not full T4/paper evidence; no release",
           "gate_factor": GATE_FACTOR, "video_cards_sha256": vsha, "run": row,
           "alive_subset": alive_subset,
           "t4h_same_seed_acc": {
               "20261401": {"A": 0.2, "B": 0.0, "C": 0.35, "D": 1.0},
               "20261402": {"A": 0.5, "B": 0.4, "C": 0.95, "D": 1.0},
               "20261403": {"A": 0.05, "B": 0.1, "C": 0.65, "D": 1.0},
           }.get(str(SEED)),
           "elapsed_s": round(time.time() - t0, 1)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
