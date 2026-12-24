# -*- coding: utf-8 -*-
"""t3a_v5_overwrite_car.py — best video+gate+fast/slow car + T2e overwrite test.
Write initial facts, then overwrite the queried key's value with a new fact via
write heads (no retrain); query new value and old residual. v12 TRAIN; 3 seeds
x 1500; NOT formal T2e/T3a; not 6.8M.
"""
import copy, json, os, random, time, torch
from t3a_v5_gated_fastslow_car import T3AGatedFastSlowCar
from t3a_v5_video_car import build_video_episode, eval_video, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards, MEMORY_LO
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_overwrite_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def overwrite_episode(ep):
    """Clone ep, overwrite the fact whose key == query key with new value."""
    e = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in ep.items()}
    wp = e["write_positions"]
    keys = e["input_ids"][wp - 2]
    vals = e["input_ids"][wp]
    qk = int(e["input_ids"][-1])
    idxs = (keys == qk).nonzero(as_tuple=False).flatten()
    if idxs.numel() == 0:
        return None, None, None
    idx = int(idxs[0])
    old = int(vals[idx])
    new = MEMORY_LO + ((old - MEMORY_LO + 1) % 16)
    e["input_ids"][wp[idx]] = new
    e["value_targets"][idx] = new - MEMORY_LO
    e["target_ids"][-1] = new
    return e, old, new


def overwrite_eval(model, cards, seed, phase, n=10):
    model.eval(); new_ok = old_ok = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_video_episode(cards, 1000 + i, phase, seed)
            e2, old, new = overwrite_episode(ep)
            if e2 is None:
                continue
            out = model.run(e2)
            pred = int(out["logits"][e2["loss_mask"]].argmax(-1))
            new_ok += int(pred == new); old_ok += int(pred == old); total += 1
    return round(new_ok / max(1, total), 4), round(old_ok / max(1, total), 4), total


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a v5 best car + T2e overwrite (new fact same key, no retrain); v12 TRAIN; 3 seeds x 1500; NOT formal T2e/T3a",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AGatedFastSlowCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_video_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ph: eval_video(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        ow = {ph: overwrite_eval(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "acc": {ph: accs[ph][0] for ph in accs},
                            "key_acc": {ph: accs[ph][1] for ph in accs},
                            "value_acc": {ph: accs[ph][2] for ph in accs},
                            "overwrite_new_acc": {ph: ow[ph][0] for ph in ow},
                            "overwrite_old_acc": {ph: ow[ph][1] for ph in ow},
                            "overwrite_n": {ph: ow[ph][2] for ph in ow},
                            "field_in_state_dict": "field_ids" in model.state_dict()})
        print("SEED", seed, "acc", {ph: accs[ph][0] for ph in accs},
              "new", {ph: ow[ph][0] for ph in ow}, "old", {ph: ow[ph][1] for ph in ow}, flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_overwrite_new"] = {ph: round(sum(r["overwrite_new_acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_overwrite_old"] = {ph: round(sum(r["overwrite_old_acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "new": res["mean_overwrite_new"], "old": res["mean_overwrite_old"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
