# -*- coding: utf-8 -*-
"""t3a_v5_video_fastslow_replay_car.py — video+gate+fast/slow car + slow replay.
Adds a 64-episode replay buffer; every 5 steps replays one episode with an
aux query/write loss. fast online, slow trained; replay buffer is NOT state_dict;
no grow/prune yet; NOT formal T4/T3a; v12 TRAIN; 3 seeds x 1500.
"""
import json, os, random, time, torch
from t3a_v5_gated_fastslow_car import T3AGatedFastSlowCar
from t3a_v5_video_car import build_video_episode, eval_video, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_video_fastslow_replay_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a v5 toy: text+image+video+memory; fact write+read+gate+fast/slow + 64-episode slow replay; no grow/prune; v12 TRAIN; 3 seeds x 1500; NOT formal T4/T3a",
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
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        buf = []; rr = random.Random(seed + 7)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_video_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            if step > 50:
                if len(buf) >= 64:
                    buf.pop(0)
                buf.append(ep)
                if step % 5 == 0:
                    er = buf[rr.randrange(len(buf))]
                    model.eval()  # no in-place fast update during replay
                    orr = model.run(er)
                    model.train()
                    loss = loss + 0.2 * (orr["query_loss"] + orr["write_loss"])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ph: eval_video(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed, "params": params,
                            "acc": {ph: accs[ph][0] for ph in accs},
                            "key_acc": {ph: accs[ph][1] for ph in accs},
                            "value_acc": {ph: accs[ph][2] for ph in accs},
                            "replay_buffer_size": 64, "replay_every": 5,
                            "fast_norm": round(float(model.fast.norm()), 3),
                            "slow_norm": round(float(model.slow.norm()), 3),
                            "fast_in_state_dict": "fast" in model.state_dict(),
                            "slow_in_state_dict": "slow" in model.state_dict(),
                            "t2_model_write": t2ev["accuracy"]["model_write"]})
        print("SEED", seed, "acc", {ph: accs[ph][0] for ph in accs},
              "key", {ph: accs[ph][1] for ph in accs},
              "val", {ph: accs[ph][2] for ph in accs}, flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "elapsed_s": res["elapsed_s"], "params": res["runs"][0]["params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
