# -*- coding: utf-8 -*-
"""T4o: T4a A/B no-replay (500+500) -> T3f all-modal interleaved read
(1500) -> slow-only replay (300). 3 seeds; toy; NOT full T4/6.8M."""
import json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_audio_formal import load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, eval_ph, phash
from t3f_allmodal_interleaved import build as build_t3f

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4o_t4a_then_t3n_slow_results.json")
SEEDS = [20261921, 20261922, 20261923]
T2_SEEDS = [20261931, 20261932, 20261933]
POOLS = ("A", "B")


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    res = {"note": "T4o: T4a A/B no-replay 500+500 -> T3f all-modal 1500 -> slow-only replay 300; 3 seeds; toy; NOT full T4/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        mapping = make_mapping(seed)
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone(); vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AFactHiddenCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        # T4a A then B no replay
        for step in range(1, 1001):
            ph = "A" if step <= 500 else "B"
            ep = build_ep(cards, (step + seed) % 200, ph, seed, mapping)
            out = model.run(ep); loss = out["query_loss"] + out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        # T3f all-modal read
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_t3f(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep); loss = out["query_loss"] + out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        noise = {ph: eval_ph(model, cards, seed, ph, mapping, 20) for ph in POOLS}
        base_before = phash(model, exclude=("slow", "fast")); slow_before = phash(model)
        for n, p in model.named_parameters():
            p.requires_grad_(n == "slow")
        opt2 = torch.optim.Adam([model.slow], lr=1e-3); model.eval()
        for step in range(1, 301):
            ph = POOLS[(step - 1) % 2]
            ep = build_ep(cards, (step + seed + 7000) % 200, ph, seed, mapping)
            out = model.run(ep); loss = out["query_loss"] + out["write_loss"]
            opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([model.slow], 1.0); opt2.step()
        base_after = phash(model, exclude=("slow", "fast")); slow_after = phash(model)
        slow = {ph: eval_ph(model, cards, seed, ph, mapping, 20) for ph in POOLS}
        row = {"seed": seed, "t2_seed": t2seed,
               "no_replay": {ph: noise[ph][0] for ph in POOLS},
               "slow_cons": {ph: slow[ph][0] for ph in POOLS},
               "base_hash_same": base_before == base_after,
               "slow_hash_changed": slow_before != slow_after,
               "fast_slow_state": "fast" in model.state_dict() and "slow" in model.state_dict()}
        res["runs"].append(row)
        print("SEED", seed, "no_replay", row["no_replay"], "slow_cons", row["slow_cons"],
              "base_same", row["base_hash_same"], "slow_changed", row["slow_hash_changed"], flush=True)
    res["mean_no_replay"] = {ph: round(sum(r["no_replay"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["mean_slow_cons"] = {ph: round(sum(r["slow_cons"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["passed"] = all(res["mean_no_replay"][ph] <= 0.5 for ph in POOLS) and \
                    all(res["mean_slow_cons"][ph] >= 0.70 for ph in POOLS) and \
                    all(r["base_hash_same"] and r["slow_hash_changed"] for r in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"no_replay": res["mean_no_replay"], "slow_cons": res["mean_slow_cons"],
                                "passed": res["passed"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
