# -*- coding: utf-8 -*-
"""t3a_v5_write_fact_car.py — T3a toy car with real write input facts.
Write phase now includes fact [MW,MK,key,MV,value]; write heads read the fact
hidden and generate memory key/value; a second pass puts generated tokens in
memory segment and queries. No teacher-forced memory tokens. 1-token toy keys;
v12 TRAIN; 3 seeds 500; NOT formal T3a/T3; not 6.8M.
"""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_shared_field_pilot import (T3ASharedFieldModel, load_v12_train_cards,
                                    T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_SPECIAL,
                                    TAG_TEXT, TAG_IMAGE, EOS, MW, MK, MV, MQ,
                                    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE,
                                    T_MEMORY_QUERY, MEMORY_LO, VALUE_POOL, PAD,
                                    TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N
from t3a_v5_write_car import T3AWriteCar, eval_phase

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_write_fact_car_1500_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def build_fact_episode(cards, idx, phase, seed, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]
    tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]
    it += [0] * (IMAGE_BLOCK_LEN - len(it))
    keys = rng.sample(range(0, 128), slots)
    vals = rng.sample(VALUE_POOL, slots)
    ids, types = [TAG_TEXT], [T_SPECIAL]
    ids += tb; types += [T_TEXT_CONTEXT] * len(tb)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_IMAGE); types.append(T_SPECIAL)
    ids += [261 + t for t in it]; types += [T_IMAGE_CONTEXT] * len(it)
    ids.append(EOS); types.append(T_SPECIAL)
    write_pos, key_tg, val_tg, mem_key_pos, mem_val_pos, value_positions = [], [], [], [], [], []
    for k, v in zip(keys, vals):
        # write-phase fact input (model sees the fact, predicts memory tokens)
        ids += [MW, MK, k, MV, v]
        types += [T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_VALUE]
        write_pos.append(len(ids) - 1)
        key_tg.append(k); val_tg.append(v - MEMORY_LO)
        # memory segment placeholders (replaced by generated tokens in pass 2)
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
            "value_targets": torch.tensor(val_tg, dtype=torch.long)}


class T3AFactWriteCar(T3AWriteCar):
    def run(self, ep):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        h1 = self.backbone_h(ids, types, pos, type_zero=False)
        wp = ep["write_positions"]
        key_logits = self.key_head(h1[wp]); val_logits = self.value_head(h1[wp])
        key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
        ids2 = ids.clone()
        ids2[ep["mem_key_positions"]] = key_pred
        ids2[ep["mem_value_positions"]] = MEMORY_LO + val_pred
        h2 = self.backbone_h(ids2, types, pos, type_zero=False)
        logits2 = self.head(h2)
        key_loss = F.cross_entropy(key_logits, ep["key_targets"])
        val_loss = F.cross_entropy(val_logits, ep["value_targets"])
        mask = ep["loss_mask"]
        qloss = F.cross_entropy(logits2[mask], ep["target_ids"][mask])
        return {"logits": logits2, "key_loss": key_loss, "value_loss": val_loss,
                "query_loss": qloss, "write_loss": key_loss + val_loss,
                "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
                "value_acc": float((val_pred == ep["value_targets"]).float().mean())}


def eval_fact(model, cards, seed, phase, n=10):
    model.eval(); ok = total = 0; kacc = vacc = 0.0
    with torch.no_grad():
        for i in range(n):
            ep = build_fact_episode(cards, 1000 + i, phase, seed)
            out = model.run(ep); m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum())
            total += int(ep["target_ids"][m].numel()); kacc += out["key_acc"]; vacc += out["value_acc"]
    return round(ok / max(1, total), 4), round(kacc / n, 4), round(vacc / n, 4)


def main():
    t0 = time.time(); torch.set_num_threads(6); cards = load_v12_train_cards()
    res = {"note": "T3a v5 toy car with write facts + two-pass key/value generation; 1-token keys; v12 TRAIN; 3 seeds x 1500; NOT formal T3a/T3; not 6.8M",
           "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AFactWriteCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        hist = []
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_fact_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step % 100 == 0 or step == 1:
                hist.append({"step": step, "query_loss": round(float(out["query_loss"].detach()), 4),
                             "key_loss": round(float(out["key_loss"].detach()), 4),
                             "value_loss": round(float(out["value_loss"].detach()), 4),
                             "key_acc": round(out["key_acc"], 3), "value_acc": round(out["value_acc"], 3)})
        accs = {ph: eval_fact(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed, "params": params,
                            "acc": {ph: accs[ph][0] for ph in accs},
                            "key_acc": {ph: accs[ph][1] for ph in accs},
                            "value_acc": {ph: accs[ph][2] for ph in accs},
                            "hist": hist, "t2_model_write": t2ev["accuracy"]["model_write"],
                            "field_in_state_dict": "field_ids" in model.state_dict()})
        print("SEED", seed, "acc", {ph: accs[ph][0] for ph in accs},
              "key", {ph: accs[ph][1] for ph in accs},
              "val", {ph: accs[ph][2] for ph in accs}, flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "elapsed_s": res["elapsed_s"], "params": res["runs"][0]["params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

