# -*- coding: utf-8 -*-
"""T4c slow-only replay ΔW on 4 phases A/B/C/D: 500 steps each no replay,
then freeze all but slow and replay all 4 phases 300 steps. 3 seeds.
NOT full T4/T3/T5/6.8M."""
import hashlib, json, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import (load_v12_train_cards, TAG_TEXT, TAG_IMAGE, TAG_VIDEO, EOS,
    T_SPECIAL, T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_VIDEO_RESERVED,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY,
    MW, MK, MV, MQ, MEMORY_LO, VALUE_POOL, PAD, TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t4_replay_continual import make_mapping

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t4d_state_reload_results.json")
SEEDS = [20261401, 20261402, 20261403]
T2_SEEDS = [20261411, 20261412, 20261413]
POOLS = {"A": list(range(0, 8)), "B": list(range(8, 16)),
         "C": list(range(16, 24)), "D": list(range(24, 32))}
VIDEO_BLOCK_LEN = 64


def build_ep(cards, idx, phase, seed, mapping, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3, "D": 4}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    vc = cards["video_cards"][idx % len(cards["video_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]; tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]; it += [0] * (IMAGE_BLOCK_LEN - len(it))
    vt = [int(t) & 3 for t in vc.get("tokens", [])][:VIDEO_BLOCK_LEN]; vt += [0] * (VIDEO_BLOCK_LEN - len(vt))
    q = rng.choice(POOLS[phase])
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


def eval_ph(model, cards, seed, phase, mapping, n=20):
    model.eval(); ok = total = 0; kw = vw = 0.0
    with torch.no_grad():
        for i in range(n):
            ep = build_ep(cards, 3000 + i, phase, seed, mapping)
            out = model.run(ep); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum()); total += int(ep["target_ids"][m].numel())
            kw += float(out["key_acc"]); vw += float(out["value_acc"])
    return round(ok / max(1, total), 4), round(kw / max(1, n), 4), round(vw / max(1, n), 4)


def phash(model, exclude=()):
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        if n in exclude:
            continue
        h.update(n.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T4d state reload after T4c slow-only replay Delta-W on 4 phases A/B/C/D; save/load state_dict (fast/slow/base) and compare output; 3 seeds; NOT full T4/grow-prune/long pruning/T3/T5/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        mapping = make_mapping(seed)
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone(); vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AFactHiddenCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 2001):
            ph = ("A", "B", "C", "D")[(step - 1) // 500]
            ep = build_ep(cards, (step + seed) % 200, ph, seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        noise = {ph: eval_ph(model, cards, seed, ph, mapping, 20) for ph in POOLS}
        base_before = phash(model, exclude=("slow", "fast")); slow_before = phash(model)
        for n, p in model.named_parameters():
            p.requires_grad_(n == "slow")
        opt2 = torch.optim.Adam([model.slow], lr=1e-3); model.eval()
        phases = list(POOLS)
        for step in range(1, 301):
            ph = phases[(step - 1) % 4]
            ep = build_ep(cards, (step + seed + 7000) % 200, ph, seed, mapping)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([model.slow], 1.0); opt2.step()
        base_after = phash(model, exclude=("slow", "fast")); slow_after = phash(model)
        slow = {ph: eval_ph(model, cards, seed, ph, mapping, 20) for ph in POOLS}
        # save/reload state_dict into a fresh model
        sfile = os.path.join(HERE, f"t4d_state_{seed}.pt")
        torch.save(model.state_dict(), sfile)
        model2 = T3AFactHiddenCar()
        model2.mem_field = model.mem_field.detach().clone()  # match variable-length buffer before load
        model2.load_state_dict(torch.load(sfile, map_location="cpu", weights_only=True))
        model2.eval()
        reload = {ph: eval_ph(model2, cards, seed, ph, mapping, 20) for ph in POOLS}
        reload_equal = all(reload[ph][0] == slow[ph][0] for ph in POOLS)
        reload_base_same = phash(model2, exclude=("slow", "fast")) == base_after
        reload_slow_same = phash(model2) == slow_after
        row = {"seed": seed, "t2_seed": t2seed,
               "no_replay": {ph: noise[ph][0] for ph in POOLS},
               "slow_cons": {ph: slow[ph][0] for ph in POOLS},
               "key_value_no_replay": {ph: {"key": noise[ph][1], "value": noise[ph][2]} for ph in POOLS},
               "base_hash_same": base_before == base_after,
               "slow_hash_changed": slow_before != slow_after,
               "fast_slow_state": "fast" in model.state_dict() and "slow" in model.state_dict(),
               "slow_norm": round(float(model.slow.norm()), 3),
               "reload": {ph: reload[ph][0] for ph in POOLS},
               "reload_equal": bool(reload_equal),
               "reload_base_same": bool(reload_base_same),
               "reload_slow_same": bool(reload_slow_same)}
        res["runs"].append(row)
        print("SEED", seed, "no_replay", row["no_replay"], "slow_cons", row["slow_cons"],
              "reload", row["reload"], "reload_equal", row["reload_equal"],
              "base_same", row["base_hash_same"], "slow_changed", row["slow_hash_changed"], flush=True)
    res["mean_no_replay"] = {ph: round(sum(r["no_replay"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["mean_slow_cons"] = {ph: round(sum(r["slow_cons"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["mean_reload"] = {ph: round(sum(r["reload"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in POOLS}
    res["reload_all_equal"] = all(r["reload_equal"] for r in res["runs"])
    res["reload_base_same_all"] = all(r["reload_base_same"] for r in res["runs"])
    res["reload_slow_same_all"] = all(r["reload_slow_same"] for r in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"no_replay": res["mean_no_replay"], "slow_cons": res["mean_slow_cons"],
                                "reload": res["mean_reload"], "reload_all_equal": res["reload_all_equal"],
                                "reload_base_same_all": res["reload_base_same_all"],
                                "reload_slow_same_all": res["reload_slow_same_all"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
