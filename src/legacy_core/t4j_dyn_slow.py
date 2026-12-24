# -*- coding: utf-8 -*-
"""T4j: T3ADynCar (H0=32, grow/prune) on 4 phases A/B/C/D 2000 steps,
then freeze all but `slow` and replay A/B/C/D 300 steps. 3 seeds.
NOT full T4/T3/T5/6.8M."""
import hashlib, json, os, random, time, torch
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, POOLS, eval_ph, phash
from t4h_dyn_neuron import T3ADynCar

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4j_dyn_slow_results.json")
SEEDS = [20261401, 20261402, 20261403]
T2_SEEDS = [20261411, 20261412, 20261413]


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4j: dyn neuron bank (H0=32, grow/prune) 4-phase 2000 no replay, then freeze all but slow and replay A/B/C/D 300; 3 seeds; NOT full T4/T3/T5/6.8M",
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
        seen = model.param_version
        for step in range(1, 2001):
            ph = ("A", "B", "C", "D")[(step - 1) // 500]
            ep = build_ep(cards, (step + seed) % 200, ph, seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.plastic_update(float(out["query_loss"].detach()), step)
            if model.param_version != seen:
                opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
                seen = model.param_version
        dyn_a = {ph: eval_ph(model, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
        active = int(model.dyn_active.sum()); bank = int(model.dyn_in.shape[0])
        grow = model.grow_events; prune = model.prune_events
        base_before = phash(model, exclude=("slow", "fast")); slow_before = phash(model)
        for n, p in model.named_parameters():
            p.requires_grad_(n == "slow")
        opt2 = torch.optim.Adam([model.slow], lr=1e-3); model.eval()
        phases = list(POOLS)
        for step in range(1, 301):
            ph = phases[(step - 1) % 4]
            ep = build_ep(cards, (step + seed + 15000) % 200, ph, seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([model.slow], 1.0); opt2.step()
        base_after = phash(model, exclude=("slow", "fast")); slow_after = phash(model)
        slow_acc = {ph: eval_ph(model, cards, seed, ph, mapping, 20)[0] for ph in POOLS}
        row = {"seed": seed, "t2_seed": t2seed, "dyn_no_slow": dyn_a, "dyn_slow": slow_acc,
               "active_neurons": active, "total_neurons_bank": bank,
               "grow_events": grow, "prune_events": prune,
               "base_unchanged": base_before == base_after,
               "slow_changed": slow_before != slow_after,
               "dyn_state": all(k in model.state_dict() for k in ("dyn_in", "dyn_out", "dyn_active", "dyn_usage")),
               "fast_slow_state": "fast" in model.state_dict() and "slow" in model.state_dict(),
               "slow_norm": round(float(model.slow.norm()), 3)}
        res["runs"].append(row)
        print("SEED", seed, "dyn_no_slow", dyn_a, "dyn_slow", slow_acc,
              "active", active, "bank", bank, "grow", grow, "prune", prune,
              "base_same", row["base_unchanged"], "slow_changed", row["slow_changed"], flush=True)
    res["mean_dyn_no_slow"] = {ph: round(sum(r["dyn_no_slow"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["mean_dyn_slow"] = {ph: round(sum(r["dyn_slow"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["passed"] = all(res["mean_dyn_slow"][ph] >= 0.85 for ph in POOLS) and all(r["dyn_state"] for r in res["runs"])
    res["any_grow_or_prune"] = any(r["grow_events"] > 0 or r["prune_events"] > 0 for r in res["runs"])
    res["base_unchanged_all"] = all(r["base_unchanged"] for r in res["runs"])
    res["slow_changed_all"] = all(r["slow_changed"] for r in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"dyn_no_slow": res["mean_dyn_no_slow"], "dyn_slow": res["mean_dyn_slow"],
                                "passed": res["passed"], "any_grow_or_prune": res["any_grow_or_prune"],
                                "base_unchanged_all": res["base_unchanged_all"],
                                "slow_changed_all": res["slow_changed_all"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
