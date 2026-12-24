# -*- coding: utf-8 -*-
"""T3n: T3f interleaved read + actual cue-routed output selection. If cue picks
modality m, read MQ logits at out_pos[m]; compare to class[m]. 3 seeds x1500.
Same T3a 353k; same-source v12; toy; NOT full T3/6.8M. Route is deterministic;
it is NOT learned cue selection."""
import json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_audio_formal import load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import (load_v12_train_cards, TAG_TEXT, TAG_IMAGE, TAG_MUSIC, TAG_VIDEO, EOS,
    T_SPECIAL, T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_VIDEO_RESERVED, T_AUDIO_RESERVED,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY, MW, MK, MV, MQ,
    MEMORY_LO, VALUE_POOL, PAD, T_PAD, TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, AUDIO_LO, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3n_t3f_route_results.json")
SEEDS = [20261871, 20261872, 20261873]
T2_SEEDS = [20261881, 20261882, 20261883]
AUDIO_LEN = 16
VIDEO_BLOCK_LEN = 64


def build(cards, idx, phase, seed, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    vc = cards["video_cards"][idx % len(cards["video_cards"])]
    ac = cards["audio_cards"][idx % len(cards["audio_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]; tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]; it += [0] * (IMAGE_BLOCK_LEN - len(it))
    vt = [int(t) & 3 for t in vc.get("tokens", [])][:VIDEO_BLOCK_LEN]; vt += [0] * (VIDEO_BLOCK_LEN - len(vt))
    at = [int(t) & 7 for t in ac.get("tokens", [])][:AUDIO_LEN]; at += [0] * (AUDIO_LEN - len(at))
    cs = [rng.randrange(4) for _ in range(4)]
    tb[-1] = cs[0]; it[-1] = cs[1]; vt[-1] = cs[2]; at[-1] = cs[3]
    blocks = [
        (TAG_TEXT, tb, T_TEXT_CONTEXT),
        (TAG_IMAGE, [261 + t for t in it], T_IMAGE_CONTEXT),
        (TAG_VIDEO, [VIDEO_LO + t for t in vt], T_VIDEO_RESERVED),
        (TAG_MUSIC, [AUDIO_LO + t for t in at], T_AUDIO_RESERVED),
    ]
    ids, types = [], []
    out_pos = []
    for tag, data, typ in blocks:
        ids.append(tag); types.append(T_SPECIAL)
        ids += data; types += [typ] * len(data)
        ids.append(EOS); types.append(T_SPECIAL)
        ids.append(MQ); types.append(T_MEMORY_QUERY)
        out_pos.append(len(ids) - 1)
    keys = rng.sample(range(0, 128), slots); vals = rng.sample(VALUE_POOL, slots)
    write_pos, key_tg, val_tg, mem_key_pos, mem_val_pos = [], [], [], [], []
    for k, v in zip(keys, vals):
        ids += [MW, MK, k, MV, v]
        types += [T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_VALUE]
        write_pos.append(len(ids) - 1); key_tg.append(k); val_tg.append(v - MEMORY_LO)
        ids += [MW, MK]; types += [T_MEMORY_WRITE, T_MEMORY_KEY]
        mem_key_pos.append(len(ids) - 1); ids.append(PAD); types.append(T_MEMORY_KEY)
        ids += [MV]; types += [T_MEMORY_VALUE]
        mem_val_pos.append(len(ids) - 1)
        ids.append(PAD); types.append(T_MEMORY_VALUE)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    for p, c in zip(out_pos, cs):
        target_ids[p] = c; loss_mask[p] = True
    return {"phase": phase, "idx": idx, "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long), "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool), "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "write_positions": torch.tensor(write_pos, dtype=torch.long),
            "mem_key_positions": torch.tensor(mem_key_pos, dtype=torch.long),
            "mem_value_positions": torch.tensor(mem_val_pos, dtype=torch.long),
            "key_targets": torch.tensor(key_tg, dtype=torch.long), "value_targets": torch.tensor(val_tg, dtype=torch.long),
            "out_pos": out_pos, "classes": cs}


def eval_all(model, cards, seed, phase, n=20):
    model.eval(); ok = [0, 0, 0, 0]; total = 0; kw = vw = 0.0
    with torch.no_grad():
        for i in range(n):
            ep = build(cards, 3000 + i, phase, seed)
            out = model.run(ep, control="full")
            logits = out["logits"]
            for j, p in enumerate(ep["out_pos"]):
                ok[j] += int(logits[p].argmax(-1) == ep["classes"][j])
            total += 1; kw += float(out["key_acc"]); vw += float(out["value_acc"])
    return [round(x / max(1, total), 4) for x in ok], round(kw / max(1, total), 4), round(vw / max(1, total), 4)


def eval_route(model, cards, seed, phase, n=20):
    model.eval(); ok = [0, 0, 0, 0]; total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build(cards, 3000 + i, phase, seed)
            out = model.run(ep, control="full")
            logits = out["logits"]
            for cue in range(4):
                p = ep["out_pos"][cue]
                ok[cue] += int(logits[p].argmax(-1) == ep["classes"][cue])
            total += 1
    return [round(x / max(1, total), 4) for x in ok]


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3n: T3f interleaved read + actual cue-routed output selection; cue m picks MQ logits at out_pos[m]; 3 seeds x1500; same-source v12; route is deterministic, not learned cue selection; NOT full T3/6.8M",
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
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        acc = {ph: eval_all(model, cards, seed, ph, 20) for ph in ("A", "B", "C")}
        route = {ph: eval_route(model, cards, seed, ph, 20) for ph in ("A", "B", "C")}
        row = {"seed": seed, "t2_seed": t2seed,
               "acc": {ph: acc[ph][0] for ph in acc}, "route": route,
               "write_acc": {ph: [acc[ph][1], acc[ph][2]] for ph in acc},
               "state_has_fast_slow": "fast" in model.state_dict() and "slow" in model.state_dict()}
        res["runs"].append(row)
        print("SEED", seed, "acc", row["acc"], flush=True)
    res["mean_acc"] = {ph: [round(sum(r["acc"][ph][j] for r in res["runs"]) / len(res["runs"]), 4) for j in range(4)]
                       for ph in ("A", "B", "C")}
    res["mean_route"] = {ph: [round(sum(r["route"][ph][j] for r in res["runs"]) / len(res["runs"]), 4) for j in range(4)]
                         for ph in ("A", "B", "C")}
    res["passed"] = all(all(v >= 0.70 for v in res["mean_acc"][ph]) for ph in ("A", "B", "C")) and \
                    all(all(v >= 0.70 for v in res["mean_route"][ph]) for ph in ("A", "B", "C"))
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "mean_route": res["mean_route"],
                                "passed": res["passed"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
