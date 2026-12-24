# -*- coding: utf-8 -*-
"""T4a replay retention: fixed 32-key mapping; train phase A then B; `full`
replays A episodes during B; `no_replay` does not. 3 seeds; 750+750 steps.
NOT full T4 (no grow-prune/long pruning/Delta-W audit); not T3/T5/6.8M."""
import json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import (load_v12_train_cards, TAG_TEXT, TAG_IMAGE, TAG_VIDEO, EOS,
    T_SPECIAL, T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_VIDEO_RESERVED,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY,
    MW, MK, MV, MQ, MEMORY_LO, VALUE_POOL, PAD, TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4_replay_continual_results.json")
SEEDS = [20261361, 20261362, 20261363]
T2_SEEDS = [20261351, 20261352, 20261353]
VIDEO_BLOCK_LEN = 64


def make_mapping(seed):
    rng = random.Random(seed * 7919 + 101)
    return {k: rng.choice(VALUE_POOL) for k in range(32)}


def build_map_episode(cards, idx, phase, seed, mapping, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    vc = cards["video_cards"][idx % len(cards["video_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]; tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]; it += [0] * (IMAGE_BLOCK_LEN - len(it))
    vt = [int(t) & 3 for t in vc.get("tokens", [])][:VIDEO_BLOCK_LEN]; vt += [0] * (VIDEO_BLOCK_LEN - len(vt))
    pool = list(range(0, 8)) if phase == "A" else list(range(16, 24))
    q = rng.choice(pool)
    fkeys = rng.sample([k for k in range(32) if k != q], slots)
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
    for k in fkeys:
        v = mapping[k]
        ids += [MW, MK, k, MV, v]
        types += [T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_VALUE]
        write_pos.append(len(ids) - 1); key_tg.append(k); val_tg.append(v - MEMORY_LO)
        ids += [MW, MK]; types += [T_MEMORY_WRITE, T_MEMORY_KEY]
        mem_key_pos.append(len(ids) - 1); ids.append(PAD); types.append(T_MEMORY_KEY)
        ids += [MV]; types += [T_MEMORY_VALUE]
        mem_val_pos.append(len(ids) - 1); value_positions.append(len(ids) - 1)
        ids.append(PAD); types.append(T_MEMORY_VALUE)
    ids.append(MQ); types.append(T_MEMORY_QUERY)
    ids.append(q); types.append(T_MEMORY_QUERY)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    target_ids[-1] = mapping[q]; loss_mask[-1] = True
    return {"phase": phase, "idx": idx, "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long), "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool), "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "write_positions": torch.tensor(write_pos, dtype=torch.long),
            "mem_key_positions": torch.tensor(mem_key_pos, dtype=torch.long),
            "mem_value_positions": torch.tensor(mem_val_pos, dtype=torch.long),
            "key_targets": torch.tensor(key_tg, dtype=torch.long), "value_targets": torch.tensor(val_tg, dtype=torch.long),
            "query": q}


def eval_map(model, cards, seed, phase, mapping, n=20):
    model.eval(); ok = total = 0; kw = vw = 0.0
    with torch.no_grad():
        for i in range(n):
            ep = build_map_episode(cards, 2000 + i, phase, seed, mapping)
            out = model.run(ep); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum()); total += int(ep["target_ids"][m].numel())
            kw += float(out["key_acc"]); vw += float(out["value_acc"])
    return round(ok / max(1, total), 4), round(kw / max(1, n), 4), round(vw / max(1, n), 4)


def train_arm(cards, seed, t2seed, mapping, replay):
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
    # phase A
    for step in range(1, 751):
        ep = build_map_episode(cards, (step + seed) % 200, "A", seed, mapping)
        out = model.run(ep)
        loss = out["query_loss"] + 1.0 * out["write_loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    # phase B (replay A every 4 steps)
    for step in range(1, 751):
        ep = build_map_episode(cards, (step + seed + 700) % 200, "B", seed, mapping)
        out = model.run(ep)
        loss = out["query_loss"] + 1.0 * out["write_loss"]
        if replay and step % 4 == 0:
            er = build_map_episode(cards, (step + seed + 3000) % 200, "A", seed, mapping)
            model.eval(); orr = model.run(er); model.train()
            loss = loss + 0.2 * (orr["query_loss"] + orr["write_loss"])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4a replay retention: 32-key fixed mapping, phase A->B, full replays A during B vs no_replay; 3 seeds; 750+750; NOT full T4/DeltaW/grow-prune/long pruning/T3/T5/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        mapping = make_mapping(seed)
        fullm = train_arm(cards, seed, t2seed, mapping, replay=True)
        norep = train_arm(cards, seed, t2seed, mapping, replay=False)
        fa, fk, fv = eval_map(fullm, cards, seed, "A", mapping)
        fb, fkb, fvb = eval_map(fullm, cards, seed, "B", mapping)
        na, nk, nv = eval_map(norep, cards, seed, "A", mapping)
        nb, nkb, nvb = eval_map(norep, cards, seed, "B", mapping)
        row = {"seed": seed, "t2_seed": t2seed,
               "full": {"A": fa, "B": fb, "key_A": fk, "value_A": fv, "key_B": fkb, "value_B": fvb},
               "no_replay": {"A": na, "B": nb, "key_A": nk, "value_A": nv, "key_B": nkb, "value_B": nvb},
               "fast_slow_state": "fast" in fullm.state_dict() and "slow" in fullm.state_dict(),
               "full_fast_norm": round(float(fullm.fast.norm()), 3), "full_slow_norm": round(float(fullm.slow.norm()), 3)}
        res["runs"].append(row)
        print("SEED", seed, "full", round(fa, 3), round(fb, 3), "no_replay", round(na, 3), round(nb, 3),
              "state", row["fast_slow_state"], flush=True)
    res["mean_model"] = {k: round(sum(r["full"][k] for r in res["runs"]) / len(res["runs"]), 4) for k in ("A", "B")}
    res["mean_no_replay"] = {k: round(sum(r["no_replay"][k] for r in res["runs"]) / len(res["runs"]), 4) for k in ("A", "B")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"full": res["mean_model"], "no_replay": res["mean_no_replay"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
