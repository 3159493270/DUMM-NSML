# -*- coding: utf-8 -*-
"""t3a_v5_controls_car.py — best video+gate+fast/slow toy car + controls.
Trains 3 seeds x 1500; evaluates full/no_memory/corrupt/no_type. v12 TRAIN;
NOT formal T3a/T3; not 6.8M; no new source.
"""
import json, os, random, time, torch
from t3a_v5_gated_fastslow_car import T3AGatedFastSlowCar
from t3a_v5_video_car import build_video_episode, eval_video, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards, PAD
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_controls_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def eval_control(model, cards, seed, phase, control, n=10):
    model.eval(); ok = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_video_episode(cards, 1000 + i, phase, seed)
            if control == "no_memory":
                ep["input_ids"][ep["mem_key_positions"]] = PAD
                ep["input_ids"][ep["mem_value_positions"]] = PAD
            elif control == "corrupt":
                idx = ep["mem_value_positions"]
                vals = ep["input_ids"][idx].clone()
                ep["input_ids"][idx] = torch.roll(vals, 1)
            elif control == "no_type":
                ep["type_ids"].zero_()
            out = model.run(ep); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum())
            total += int(ep["target_ids"][m].numel())
    return round(ok / max(1, total), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a v5 video+gate+fast/slow car + full/no_memory/corrupt/no_type controls; v12 TRAIN; 3 seeds x 1500; NOT formal T3a/T3; not 6.8M",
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
        accs = {}
        for ctrl in ("full", "no_memory", "corrupt", "no_type"):
            accs[ctrl] = {ph: eval_control(model, cards, seed, ph, ctrl, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "acc": accs})
        print("SEED", seed, "full", accs["full"], "no_mem", accs["no_memory"], "corrupt", accs["corrupt"], "no_type", accs["no_type"], flush=True)
    res["mean"] = {ctrl: {ph: round(sum(r["acc"][ctrl][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")} for ctrl in ("full", "no_memory", "corrupt", "no_type")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean": res["mean"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
