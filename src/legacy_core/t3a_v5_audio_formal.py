# -*- coding: utf-8 -*-
"""T3b-audio smoke: audio (music cards) enters the same V=525 unified field
with text/image/video/NSML memory; checks memory-causal controls survive.
NOT audio understanding, NOT formal T3, NOT 6.8M/T4/T5."""
import json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_gated_fastslow_car import T3AGatedFastSlowCar
from t3a_shared_field_pilot import (
    load_v12_train_cards, TAG_TEXT, TAG_IMAGE, TAG_MUSIC, TAG_VIDEO, EOS,
    T_SPECIAL, T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_VIDEO_RESERVED, T_AUDIO_RESERVED,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY,
    MW, MK, MV, MQ, MEMORY_LO, VALUE_POOL, PAD, T_PAD,
    TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, AUDIO_LO, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_audio_formal_results.json")
SEEDS = [20261281, 20261282, 20261283]
T2_SEEDS = [20261291, 20261292, 20261293]
VIDEO_BLOCK_LEN = 64


def load_audio_cards():
    p = os.path.join(os.path.dirname(HERE), "教材", "扩展", "v12", "music_cards.json")
    d = json.load(open(p, encoding="utf-8"))
    cards = [c for c in d.get("cards", []) if c.get("split") == "train"]
    return cards


def build_audio_episode(cards, idx, phase, seed, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    ac = cards["audio_cards"][idx % len(cards["audio_cards"])]
    vc = cards["video_cards"][idx % len(cards["video_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]; tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]; it += [0] * (IMAGE_BLOCK_LEN - len(it))
    at = [int(t) & 7 for t in ac.get("tokens", [])][:VIDEO_BLOCK_LEN]; at += [0] * (VIDEO_BLOCK_LEN - len(at))
    vt = [int(t) & 3 for t in vc.get("tokens", [])][:VIDEO_BLOCK_LEN]; vt += [0] * (VIDEO_BLOCK_LEN - len(vt))
    keys = rng.sample(range(0, 128), slots); vals = rng.sample(VALUE_POOL, slots)
    ids, types = [TAG_TEXT], [T_SPECIAL]
    ids += tb; types += [T_TEXT_CONTEXT] * len(tb)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_IMAGE); types.append(T_SPECIAL)
    ids += [261 + t for t in it]; types += [T_IMAGE_CONTEXT] * len(it)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_MUSIC); types.append(T_SPECIAL)
    audio_start = len(ids)
    ids += [AUDIO_LO + t for t in at]; types += [T_AUDIO_RESERVED] * len(at)
    audio_end = len(ids)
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
    q = rng.randrange(slots); qk = keys[q]
    ids.append(MQ); types.append(T_MEMORY_QUERY)
    ids.append(qk); types.append(T_MEMORY_QUERY)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    target_ids[-1] = vals[q]; loss_mask[-1] = True
    return {"phase": phase, "idx": idx, "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long),
            "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "write_positions": torch.tensor(write_pos, dtype=torch.long),
            "mem_key_positions": torch.tensor(mem_key_pos, dtype=torch.long),
            "mem_value_positions": torch.tensor(mem_val_pos, dtype=torch.long),
            "key_targets": torch.tensor(key_tg, dtype=torch.long),
            "value_targets": torch.tensor(val_tg, dtype=torch.long),
            "audio_start": audio_start, "audio_end": audio_end,
            "audio_card_id": ac.get("id")}


def eval_control(model, cards, seed, phase, control, n=10, no_audio=False):
    model.eval(); ok = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_audio_episode(cards, 1000 + i, phase, seed)
            if no_audio:
                ep["input_ids"][ep["audio_start"]:ep["audio_end"]] = PAD
                ep["type_ids"][ep["audio_start"]:ep["audio_end"]] = T_PAD
            if control == "no_memory":
                ep["input_ids"][ep["mem_key_positions"]] = PAD
                ep["input_ids"][ep["mem_value_positions"]] = PAD
            elif control == "corrupt":
                idx = ep["mem_value_positions"]; vals = ep["input_ids"][idx].clone()
                ep["input_ids"][idx] = torch.roll(vals, 1)
            elif control == "no_type":
                ep["type_ids"].zero_()
            out = model.run(ep, control=control); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum())
            total += int(ep["target_ids"][m].numel())
    return round(ok / max(1, total), 4)


def eval_write_acc(model, cards, seed, phase, n=10):
    model.eval(); kacc = vacc = 0.0; total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_audio_episode(cards, 1000 + i, phase, seed)
            out = model.run(ep, control="full")
            kacc += float(out["key_acc"]); vacc += float(out["value_acc"]); total += 1
    return round(kacc / max(1, total), 4), round(vacc / max(1, total), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards()
    from t3a_v5_video_car import load_video_cards
    vs, vsha = load_video_cards()
    cards["video_cards"] = vs
    cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3b-audio smoke: audio (music cards) in same V=525 field + memory-causal controls; v12 TRAIN only; same-source; 3 new seeds x1500; NOT audio understanding, NOT full T3/T4/T5/6.8M",
           "video_cards_sha256": vsha, "audio_cards": len(cards["audio_cards"]), "runs": []}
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
            ep = build_audio_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ctrl: {ph: eval_control(model, cards, seed, ph, ctrl, 10) for ph in ("A", "B", "C")}
                for ctrl in ("full", "no_memory", "corrupt", "no_type")}
        noaud = {ph: eval_control(model, cards, seed, ph, "full", 10, no_audio=True) for ph in ("A", "B", "C")}
        wacc = {ph: dict(zip(("key", "value"), eval_write_acc(model, cards, seed, ph, 10))) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "acc": accs, "no_audio": noaud, "write_acc": wacc})
        print("SEED", seed, "full", accs["full"], "no_mem", accs["no_memory"],
              "corrupt", accs["corrupt"], "no_type", accs["no_type"],
              "no_audio", noaud, "write", wacc, flush=True)
    res["mean"] = {ctrl: {ph: round(sum(r["acc"][ctrl][ph] for r in res["runs"]) / len(res["runs"]), 4)
                          for ph in ("A", "B", "C")} for ctrl in ("full", "no_memory", "corrupt", "no_type")}
    res["mean_no_audio"] = {ph: round(sum(r["no_audio"][ph] for r in res["runs"]) / len(res["runs"]), 4)
                            for ph in ("A", "B", "C")}
    res["mean_write"] = {ph: {k: round(sum(r["write_acc"][ph][k] for r in res["runs"]) / len(res["runs"]), 4)
                               for k in ("key", "value")} for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean": res["mean"], "no_audio": res["mean_no_audio"],
                                "mean_write": res["mean_write"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
