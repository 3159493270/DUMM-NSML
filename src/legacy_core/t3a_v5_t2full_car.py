# -*- coding: utf-8 -*-
"""t3a_v5_t2full_car.py — T3a v5 toy car with T2a key+value write heads.
Toy variant: 1-token memory keys (0..127); T2a key rows 0..127 and value rows
128..143 copied frozen; no teacher-forced keys/values; v12 TRAIN; NOT formal.
"""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_shared_field_pilot import (T3ASharedFieldModel, load_v12_train_cards,
                                    T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_SPECIAL,
                                    TAG_TEXT, TAG_IMAGE, EOS, MW, MK, MV, MQ,
                                    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE,
                                    T_MEMORY_QUERY, MEMORY_LO, VALUE_POOL,
                                    TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_t2full_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def build_1key_episode(cards, idx, phase, seed):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]
    tb += [0] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]
    it += [0] * (IMAGE_BLOCK_LEN - len(it))
    keys = rng.sample(range(0, 128), 2)
    vals = rng.sample(VALUE_POOL, 2)
    ids, types = [TAG_TEXT], [T_SPECIAL]
    ids += tb; types += [T_TEXT_CONTEXT] * len(tb)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_IMAGE); types.append(T_SPECIAL)
    ids += [261 + t for t in it]; types += [T_IMAGE_CONTEXT] * len(it)
    ids.append(EOS); types.append(T_SPECIAL)
    key_cursors, key_targets, val_cursors, val_targets, value_positions = [], [], [], [], []
    for k, v in zip(keys, vals):
        ids += [MW, MK]; types += [T_MEMORY_WRITE, T_MEMORY_KEY]
        key_cursors.append(len(ids) - 1)  # hidden at MK predicts key
        key_targets.append(k)
        ids.append(k); types.append(T_MEMORY_KEY)
        ids.append(MV); types.append(T_MEMORY_VALUE)
        val_cursors.append(len(ids) - 1)  # hidden at MV predicts value
        val_targets.append(v - MEMORY_LO)
        value_positions.append(len(ids))
        ids.append(v); types.append(T_MEMORY_VALUE)
    q = rng.randrange(2); qk = keys[q]
    ids.append(MQ); types.append(T_MEMORY_QUERY)
    ids.append(qk); types.append(T_MEMORY_QUERY)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    target_ids[-1] = vals[q]; loss_mask[-1] = True
    return {"phase": phase, "idx": idx,
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long),
            "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "key_cursor_positions": torch.tensor(key_cursors, dtype=torch.long),
            "key_targets": torch.tensor(key_targets, dtype=torch.long),
            "value_cursor_positions": torch.tensor(val_cursors, dtype=torch.long),
            "value_targets": torch.tensor(val_targets, dtype=torch.long),
            "value_positions": torch.tensor(value_positions, dtype=torch.long)}


class T3AT2FullCar(T3ASharedFieldModel):
    def __init__(self):
        super().__init__(use_modality_adapter=False)
        d = self.d
        self.key_head = nn.Linear(d, 128)
        self.value_head = nn.Linear(d, VAL_N)
        # drop provisional 64-way write head
        self.write_head = nn.Identity()

    def forward_episode(self, ep, control="full"):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        self.field_ids = ids.detach().clone(); self.last_type_ids = types.detach().clone()
        h = self.backbone_h(ids, types, pos, type_zero=False)
        logits = self.head(h)
        kc = ep["key_cursor_positions"]; kt = ep["key_targets"]
        vc = ep["value_cursor_positions"]; vt = ep["value_targets"]
        key_logits = self.key_head(h[kc]); key_loss = F.cross_entropy(key_logits, kt)
        val_logits = self.value_head(h[vc]); val_loss = F.cross_entropy(val_logits, vt)
        mask = ep["loss_mask"]; q = F.cross_entropy(logits[mask], ep["target_ids"][mask])
        return {"logits": logits, "key_loss": key_loss, "value_loss": val_loss,
                "query_loss": q, "write_loss": key_loss + val_loss,
                "key_acc": float((key_logits.argmax(-1) == kt).float().mean()),
                "value_acc": float((val_logits.argmax(-1) == vt).float().mean())}


def eval_phase(model, cards, seed, phase, n=10):
    model.eval(); ok = 0; total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_1key_episode(cards, 1000 + i, phase, seed)
            out = model.forward_episode(ep)
            m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum())
            total += int(ep["target_ids"][m].numel())
    return round(ok / max(1, total), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6); cards = load_v12_train_cards()
    res = {"note": "T3a v5 toy car with T2a key+value write heads frozen; 1-token toy keys; v12 TRAIN; 3 seeds x 500; NOT formal T3a/T3",
           "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        with torch.no_grad():
            kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
            vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
            vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AT2FullCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        for p in list(model.key_head.parameters()) + list(model.value_head.parameters()):
            p.requires_grad = False
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        hist = []
        for step in range(1, 501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_1key_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.forward_episode(ep)
            loss = out["query_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step % 100 == 0 or step == 1:
                hist.append({"step": step, "query_loss": round(float(out["query_loss"].detach()), 4),
                             "key_loss": round(float(out["key_loss"].detach()), 4),
                             "value_loss": round(float(out["value_loss"].detach()), 4),
                             "key_acc": round(out["key_acc"], 3), "value_acc": round(out["value_acc"], 3)})
        accs = {ph: eval_phase(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed, "params": params, "acc": accs,
                            "hist": hist, "t2_model_write": t2ev["accuracy"]["model_write"],
                            "key_head_frozen": True, "value_head_frozen": True,
                            "field_in_state_dict": "field_ids" in model.state_dict()})
        print("SEED", seed, "acc", accs, "key/value last", hist[-1]["key_acc"], hist[-1]["value_acc"], flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "elapsed_s": res["elapsed_s"], "params": res["runs"][0]["params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
