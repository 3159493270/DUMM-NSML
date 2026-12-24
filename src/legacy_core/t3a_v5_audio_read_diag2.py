# -*- coding: utf-8 -*-
"""T3b audio-read diagnostic v2: move audio segment right before query; target
balanced audio pos 36. 1 seed x 300, NOT formal."""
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


def eval_read(model, cards, seed, phase, no_audio=False, n=10):
    model.eval(); ok = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_audio_last(cards, 1000 + i, phase, seed)
            if no_audio:
                ep["input_ids"][ep["audio_start"]:ep["audio_end"]] = PAD
                ep["type_ids"][ep["audio_start"]:ep["audio_end"]] = T_PAD
            out = model.run(ep, control="full"); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum()); total += int(ep["target_ids"][m].numel())
    return round(ok / max(1, total), 4)


def main():
    torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, _ = load_video_cards(); cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    seed, t2seed = 20261321, 20261331
    torch.manual_seed(t2seed); random.seed(t2seed)
    t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
    kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
    vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone(); vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
    torch.manual_seed(seed); random.seed(seed)
    model = T3AFactHiddenCar()
    model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
    model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
    for step in range(1, 301):
        ph = ("A", "B", "C")[(step - 1) % 3]
        ep = build_audio_last(cards, (step // 3 + seed) % 200, ph, seed)
        out = model.run(ep)
        loss = out["query_loss"] + 1.0 * out["write_loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step in (1, 50, 100, 200, 300):
            print(step, "q", round(out["query_loss"].item(), 3), "write", round(out["write_loss"].item(), 3), flush=True)
    print("EVAL", "full", {ph: eval_read(model, cards, seed, ph, False, 10) for ph in ("A", "B", "C")},
          "no_audio", {ph: eval_read(model, cards, seed, ph, True, 10) for ph in ("A", "B", "C")}, flush=True)


if __name__ == "__main__":
    main()
