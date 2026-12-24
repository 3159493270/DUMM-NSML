# -*- coding: utf-8 -*-
"""T4b slow-only replay ΔW: A 750 + B 750 no replay, then freeze all but
`slow` and replay A/B 300 steps. 3 seeds. NOT full T4/T3/T5/6.8M."""
import json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t4_replay_continual import make_mapping, build_map_episode, eval_map

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4b_slow_consolidation_results.json")
SEEDS = [20261371, 20261372, 20261373]
T2_SEEDS = [20261381, 20261382, 20261383]


def param_hash(model, exclude=()):
    h = __import__("hashlib").sha256()
    for n, p in model.named_parameters():
        if n in exclude:
            continue
        h.update(n.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4b slow-only replay Delta-W: A->B no replay, then freeze base/GRU/head/reader, train slow only on A/B replay 300; 3 seeds; NOT full T4 (no grow-prune/long pruning)",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        mapping = make_mapping(seed)
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AFactHiddenCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 751):
            ep = build_map_episode(cards, (step + seed) % 200, "A", seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        for step in range(1, 751):
            ep = build_map_episode(cards, (step + seed + 700) % 200, "B", seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        nr_a, nr_ka, nr_va = eval_map(model, cards, seed, "A", mapping, 20)
        nr_b, nr_kb, nr_vb = eval_map(model, cards, seed, "B", mapping, 20)
        slow_before = param_hash(model, exclude=())
        base_before = param_hash(model, exclude=("slow", "fast"))
        # freeze all except slow
        for n, p in model.named_parameters():
            p.requires_grad_(n == "slow")
        opt2 = torch.optim.Adam([model.slow], lr=1e-3)
        model.eval()  # no fast in-place update
        for step in range(1, 301):
            ph = "A" if step % 2 == 1 else "B"
            ep = build_map_episode(cards, (step + seed + 5000) % 200, ph, seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([model.slow], 1.0); opt2.step()
        base_after = param_hash(model, exclude=("slow", "fast"))
        slow_after = param_hash(model, exclude=())
        sc_a, sc_ka, sc_va = eval_map(model, cards, seed, "A", mapping, 20)
        sc_b, sc_kb, sc_vb = eval_map(model, cards, seed, "B", mapping, 20)
        row = {"seed": seed, "t2_seed": t2seed,
               "no_replay": {"A": nr_a, "B": nr_b, "key_A": nr_ka, "value_A": nr_va, "key_B": nr_kb, "value_B": nr_vb},
               "slow_cons": {"A": sc_a, "B": sc_b, "key_A": sc_ka, "value_A": sc_va, "key_B": sc_kb, "value_B": sc_vb},
               "base_hash_same": base_before == base_after,
               "slow_hash_changed": slow_before != slow_after,
               "fast_slow_state": "fast" in model.state_dict() and "slow" in model.state_dict(),
               "slow_norm": round(float(model.slow.norm()), 3)}
        res["runs"].append(row)
        print("SEED", seed, "no_replay", round(nr_a, 3), round(nr_b, 3),
              "slow_cons", round(sc_a, 3), round(sc_b, 3), "base_same", row["base_hash_same"],
              "slow_changed", row["slow_hash_changed"], flush=True)
    res["mean_no_replay"] = {k: round(sum(r["no_replay"][k] for r in res["runs"]) / len(res["runs"]), 4) for k in ("A", "B")}
    res["mean_slow_cons"] = {k: round(sum(r["slow_cons"][k] for r in res["runs"]) / len(res["runs"]), 4) for k in ("A", "B")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"no_replay": res["mean_no_replay"], "slow_cons": res["mean_slow_cons"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
