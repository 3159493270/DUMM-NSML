# -*- coding: utf-8 -*-
"""T3b audio-read v2: 16-token audio right before query, target audio pos5;
eval uses 8 balanced audio cards (2 each of target 3/4/5/6). 3 fresh seeds x1500.
NOT audio understanding / full T3 / T4 / T5 / 6.8M."""
import json, os, random, time, torch
from t3a_v5_audio_formal import load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_shared_field_pilot import (load_v12_train_cards, TAG_TEXT, TAG_IMAGE, TAG_MUSIC, TAG_VIDEO, EOS,
    T_SPECIAL, T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_VIDEO_RESERVED, T_AUDIO_RESERVED,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY, MW, MK, MV, MQ,
    MEMORY_LO, VALUE_POOL, PAD, T_PAD, TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, AUDIO_LO, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_audio_read_v2_results.json")
SEEDS = [20261331, 20261332, 20261333]
T2_SEEDS = [20261341, 20261342, 20261343]
POS = 5
AUDIO_LEN = 16
VIDEO_BLOCK_LEN = 64


def build_audio_last(cards, idx, phase, seed, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    ac = cards["audio_cards"][idx % len(cards["audio_cards"])]
    vc = cards["video_cards"][idx % len(cards["video_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]; tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]; it += [0] * (IMAGE_BLOCK_LEN - len(it))
    at = [int(t) & 7 for t in ac.get("tokens", [])][:AUDIO_LEN]; at += [0] * (AUDIO_LEN - len(at))
    vt = [int(t) & 3 for t in vc.get("tokens", [])][:VIDEO_BLOCK_LEN]; vt += [0] * (VIDEO_BLOCK_LEN - len(vt))
    keys = rng.sample(range(0, 128), slots); vals = rng.sample(VALUE_POOL, slots)
    ids, types = [TAG_TEXT], [T_SPECIAL]
    ids += tb; types += [T_TEXT_CONTEXT] * len(tb)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_IMAGE); types.append(T_SPECIAL)
    ids += [261 + t for t in it]; types += [T_IMAGE_CONTEXT] * len(it)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_VIDEO); types.append(T_SPECIAL)
    ids += [VIDEO_LO + t for t in vt]; types += [T_VIDEO_RESERVED] * len(vt)
    ids.append(EOS); types.append(T_SPECIAL)
    write_pos, key_tg, val_tg, mem_key_pos, mem_val_pos, value_positions = [], [], [], [], [], []
    for k, v in zip(keys, vals):
        ids += [MW, MK, k, MV, v]
        types += [T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_VALUE]
        write_pos.append(len(ids) - 1); key_tg.append(k); val_tg.append(v - MEMORY_LO)
        ids += [MW, MK]; types += [T_MEMORY_WRITE, T_MEMORY_KEY]
        mem_key_pos.append(len(ids) - 1); ids.append(PAD); types.append(T_MEMORY_KEY)
        ids += [MV]; types += [T_MEMORY_VALUE]
        mem_val_pos.append(len(ids) - 1); value_positions.append(len(ids) - 1)
        ids.append(PAD); types.append(T_MEMORY_VALUE)
    ids.append(TAG_MUSIC); types.append(T_SPECIAL)
    a_start = len(ids)
    ids += [AUDIO_LO + t for t in at]; types += [T_AUDIO_RESERVED] * len(at)
    a_end = len(ids)
    ids.append(EOS); types.append(T_SPECIAL)
    q = rng.randrange(slots); qk = keys[q]
    ids.append(MQ); types.append(T_MEMORY_QUERY)
    ids.append(qk); types.append(T_MEMORY_QUERY)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    target_ids[-1] = int(ids[a_start + POS]); loss_mask[-1] = True
    return {"phase": phase, "idx": idx, "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long), "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool), "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "write_positions": torch.tensor(write_pos, dtype=torch.long),
            "mem_key_positions": torch.tensor(mem_key_pos, dtype=torch.long),
            "mem_value_positions": torch.tensor(mem_val_pos, dtype=torch.long),
            "key_targets": torch.tensor(key_tg, dtype=torch.long), "value_targets": torch.tensor(val_tg, dtype=torch.long),
            "audio_start": a_start, "audio_end": a_end, "audio_target": int(ids[a_start + POS])}


def balanced_audio(cards):
    out = []
    for tok in (3, 4, 5, 6):
        cand = [c for c in cards["audio_cards"] if int(c["tokens"][POS]) == tok]
        out += cand[:2]
    return out


def eval_read(model, cards, seed, phase, no_audio=False, n=8):
    model.eval(); ok = total = 0
    evcards = dict(cards); evcards["audio_cards"] = balanced_audio(cards)
    n = min(n, len(evcards["audio_cards"]))
    with torch.no_grad():
        for i in range(n):
            ep = build_audio_last(evcards, i, phase, seed)
            if no_audio:
                ep["input_ids"][ep["audio_start"]:ep["audio_end"]] = PAD
                ep["type_ids"][ep["audio_start"]:ep["audio_end"]] = T_PAD
            out = model.run(ep, control="full"); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum()); total += int(ep["target_ids"][m].numel())
    return round(ok / max(1, total), 4)


def eval_write_acc(model, cards, seed, phase, n=8):
    model.eval(); kacc = vacc = 0.0; total = 0
    evcards = dict(cards); evcards["audio_cards"] = balanced_audio(cards)
    with torch.no_grad():
        for i in range(n):
            ep = build_audio_last(evcards, i, phase, seed)
            out = model.run(ep, control="full")
            kacc += float(out["key_acc"]); vacc += float(out["value_acc"]); total += 1
    return round(kacc / max(1, total), 4), round(vacc / max(1, total), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3b-audio read v2: 16-token audio right before query, target pos5; balanced 8 eval cards (2 each of 3/4/5/6); v12 TRAIN only same-source; 3 new seeds x1500; NOT audio understanding/full T3/T4/T5/6.8M",
           "video_cards_sha256": vsha, "balanced_targets": [int(c["tokens"][POS]) for c in balanced_audio(cards)], "runs": []}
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
            ep = build_audio_last(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        full = {ph: eval_read(model, cards, seed, ph, False, 8) for ph in ("A", "B", "C")}
        noaud = {ph: eval_read(model, cards, seed, ph, True, 8) for ph in ("A", "B", "C")}
        wacc = {ph: dict(zip(("key", "value"), eval_write_acc(model, cards, seed, ph, 8))) for ph in ("A", "B", "C")}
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
