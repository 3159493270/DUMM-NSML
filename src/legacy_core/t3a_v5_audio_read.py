# -*- coding: utf-8 -*-
"""T3b-audio read-causality smoke: target is the audio token at fixed audio
position 5; full vs no_audio. NOT audio understanding/T3 complete/T4/T5/6.8M."""
import json, os, random, time, torch
from t3a_v5_audio_formal import build_audio_episode, load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_shared_field_pilot import load_v12_train_cards, PAD, T_PAD
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_audio_read_results.json")
SEEDS = [20261301, 20261302, 20261303]
T2_SEEDS = [20261311, 20261312, 20261313]
AUDIO_POS = 5


def build_read_episode(cards, idx, phase, seed, slots=2):
    ep = build_audio_episode(cards, idx, phase, seed, slots=slots)
    tok = int(ep["input_ids"][ep["audio_start"] + AUDIO_POS])
    ep["target_ids"][-1] = tok
    ep["loss_mask"][-1] = True
    ep["audio_target"] = tok
    return ep


def eval_read(model, cards, seed, phase, no_audio=False, n=10):
    model.eval(); ok = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_read_episode(cards, 1000 + i, phase, seed)
            if no_audio:
                ep["input_ids"][ep["audio_start"]:ep["audio_end"]] = PAD
                ep["type_ids"][ep["audio_start"]:ep["audio_end"]] = T_PAD
            out = model.run(ep, control="full"); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum())
            total += int(ep["target_ids"][m].numel())
    return round(ok / max(1, total), 4)


def eval_write_acc(model, cards, seed, phase, n=10):
    model.eval(); kacc = vacc = 0.0; total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_read_episode(cards, 1000 + i, phase, seed)
            out = model.run(ep, control="full")
            kacc += float(out["key_acc"]); vacc += float(out["value_acc"]); total += 1
    return round(kacc / max(1, total), 4), round(vacc / max(1, total), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs
    cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3b-audio read-causality smoke: target AUDIO_LO+token at fixed audio pos 5; full vs no_audio; v12 TRAIN only, same-source; 3 new seeds x1500; NOT audio understanding/T3/T4/T5/6.8M",
           "video_cards_sha256": vsha, "audio_cards": len(cards["audio_cards"]), "audio_pos": AUDIO_POS, "runs": []}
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
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_read_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        full = {ph: eval_read(model, cards, seed, ph, False, 10) for ph in ("A", "B", "C")}
        noaud = {ph: eval_read(model, cards, seed, ph, True, 10) for ph in ("A", "B", "C")}
        wacc = {ph: dict(zip(("key", "value"), eval_write_acc(model, cards, seed, ph, 10))) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "full": full, "no_audio": noaud, "write_acc": wacc})
        print("SEED", seed, "full", full, "no_audio", noaud, "write", wacc, flush=True)
    res["mean_full"] = {ph: round(sum(r["full"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_no_audio"] = {ph: round(sum(r["no_audio"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_write"] = {ph: {k: round(sum(r["write_acc"][ph][k] for r in res["runs"]) / len(res["runs"]), 4)
                               for k in ("key", "value")} for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"full": res["mean_full"], "no_audio": res["mean_no_audio"],
                                "write": res["mean_write"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
