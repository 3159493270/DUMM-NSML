# -*- coding: utf-8 -*-
"""T3k: two-stage all-modal: stage1 T3f interleaved read (1500), stage2 T3i
final cue select (500). 3 seeds; same T3a 353k; NOT full T3/6.8M."""
import json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_audio_formal import load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t3f_allmodal_interleaved import build as build_t3f
from t3i_allmodal_interleaved_sel import build as build_t3i, eval_all as eval_t3i

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3k_allmodal_twostage_results.json")
SEEDS = [20261831, 20261832, 20261833]
T2_SEEDS = [20261841, 20261842, 20261843]


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3k two-stage: stage1 T3f interleaved 1500; stage2 T3i final cue 500; 3 seeds; same-source v12; NOT full T3/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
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
        # stage 1: T3f interleaved 4-MQ read
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_t3f(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        # stage 2: T3i final cue (all MQ + selected final)
        for step in range(1, 501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_t3i(cards, (step // 3 + seed + 1000) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        full = {ph: eval_t3i(model, cards, seed, ph, False, 8) for ph in ("A", "B", "C")}
        nocue = {ph: eval_t3i(model, cards, seed, ph, True, 8) for ph in ("A", "B", "C")}
        row = {"seed": seed, "t2_seed": t2seed,
               "full": {ph: full[ph][0] for ph in full}, "no_cue": {ph: nocue[ph][0] for ph in nocue},
               "write_acc": {ph: [full[ph][1], full[ph][2]] for ph in full},
               "state_has_fast_slow": "fast" in model.state_dict() and "slow" in model.state_dict()}
        res["runs"].append(row)
        print("SEED", seed, "full", row["full"], "no_cue", row["no_cue"], flush=True)
    res["mean_full"] = {ph: {m: round(sum(r["full"][ph][m] for r in res["runs"]) / len(res["runs"]), 4) for m in range(4)}
                        for ph in ("A", "B", "C")}
    res["mean_no_cue"] = {ph: {m: round(sum(r["no_cue"][ph][m] for r in res["runs"]) / len(res["runs"]), 4) for m in range(4)}
                          for ph in ("A", "B", "C")}
    res["passed"] = all(res["mean_full"][ph][m] >= 0.70 for ph in ("A", "B", "C") for m in range(4)) and \
                    all(res["mean_no_cue"][ph][m] <= 0.40 for ph in ("A", "B", "C") for m in range(4))
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"full": res["mean_full"], "no_cue": res["mean_no_cue"],
                                "passed": res["passed"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
