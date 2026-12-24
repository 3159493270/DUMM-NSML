# -*- coding: utf-8 -*-
"""T4q: dynamic neurons vs no-dyn on a nonlinear 32-key mapping, 4 phases
(250 steps each, 1000 total), 3 seeds. No slow replay. Smoke; NOT full T4."""
import json, os, random, time, torch
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards, MEMORY_LO
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, POOLS, eval_ph
from t4h_dyn_neuron import T3ADynCar
from t3a_v5_facthidden_car import T3AFactHiddenCar

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4q_dyn_nonlinear_results.json")
SEEDS = [20261651, 20261652, 20261653]
T2_SEEDS = [20261661, 20261662, 20261663]

# deterministic nonlinear key->value mapping (0..15)
NONLINEAR = {k: MEMORY_LO + (((k * 7 + (k * k) % 13) ^ (k >> 2)) & 15) for k in range(32)}


def train_arm(model_cls, seed, t2seed, dyn):
    torch.manual_seed(t2seed); random.seed(t2seed)
    t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
    kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
    vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
    vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
    torch.manual_seed(seed); random.seed(seed)
    model = model_cls()
    model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
    model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
    seen = model.param_version if dyn else 0
    for step in range(1, 1001):
        ph = ("A", "B", "C", "D")[(step - 1) // 250]
        ep = build_ep(cards, (step + seed) % 200, ph, seed, NONLINEAR)
        out = model.run(ep)
        loss = out["query_loss"] + 1.0 * out["write_loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if dyn:
            model.plastic_update(float(out["query_loss"].detach()), step)
            if model.param_version != seen:
                opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
                seen = model.param_version
    return model


def main():
    global cards
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4q dynamic neuron vs no-dyn on nonlinear 32-key mapping; 4 phases x250 (1000), 3 seeds, no slow replay; NOT full T4/T3/T5/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        nond = train_arm(T3AFactHiddenCar, seed, t2seed, dyn=False)
        dynm = train_arm(T3ADynCar, seed, t2seed, dyn=True)
        na = {ph: eval_ph(nond, cards, seed, ph, NONLINEAR, 20)[0] for ph in POOLS}
        da = {ph: eval_ph(dynm, cards, seed, ph, NONLINEAR, 20)[0] for ph in POOLS}
        row = {"seed": seed, "t2_seed": t2seed, "no_dyn": na, "dyn": da,
               "active": int(dynm.dyn_active.sum()), "bank": int(dynm.dyn_in.shape[0]),
               "grow": dynm.grow_events, "prune": dynm.prune_events,
               "dyn_state": all(k in dynm.state_dict() for k in ("dyn_in", "dyn_out", "dyn_active", "dyn_usage"))}
        res["runs"].append(row)
        print("SEED", seed, "no_dyn", na, "dyn", da, "active", row["active"], "grow", row["grow"], "prune", row["prune"], flush=True)
    res["mean_no_dyn"] = {ph: round(sum(r["no_dyn"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["mean_dyn"] = {ph: round(sum(r["dyn"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["gap"] = {ph: round(res["mean_dyn"][ph] - res["mean_no_dyn"][ph], 4) for ph in POOLS}
    res["passed"] = any(res["gap"][ph] >= 0.10 for ph in ("A", "B")) and all(r["dyn_state"] for r in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"no_dyn": res["mean_no_dyn"], "dyn": res["mean_dyn"], "gap": res["gap"],
                                "passed": res["passed"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
