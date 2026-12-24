# -*- coding: utf-8 -*-
"""t3a_v5_facthidden_overwrite_car.py — fact-hidden car + T2e overwrite.
Facts are hidden at query; write new fact for query key; query must use memory.
v12 TRAIN; 3 seeds x 1500; NOT formal T2e/T3a; not 6.8M.
"""
import json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_overwrite_car import overwrite_episode, overwrite_eval
from t3a_v5_video_car import build_video_episode, eval_video, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_facthidden_overwrite_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a fact-hidden car + T2e overwrite (same-key new value; facts hidden at query); v12 TRAIN; 3 seeds x 1500; NOT formal T2e/T3a",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AFactHiddenCar()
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
                            "overwrite_new_acc": {ph: ow[ph][0] for ph in ow},
                            "overwrite_old_acc": {ph: ow[ph][1] for ph in ow},
                            "overwrite_n": {ph: ow[ph][2] for ph in ow}})
        print("SEED", seed, "acc", {ph: accs[ph][0] for ph in accs},
              "new", {ph: ow[ph][0] for ph in ow}, "old", {ph: ow[ph][1] for ph in ow}, flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_new"] = {ph: round(sum(r["overwrite_new_acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_old"] = {ph: round(sum(r["overwrite_old_acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "new": res["mean_new"], "old": res["mean_old"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
