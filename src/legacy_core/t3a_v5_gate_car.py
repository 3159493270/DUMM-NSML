# -*- coding: utf-8 -*-
"""t3a_v5_gate_car.py — T3a fact-hidden car + write/skip gate (T2b step).
Toy T2b-style duplicate task: two facts with same key; first write, second
duplicate skip; no explicit cue; gate_head(h at fact) decides; memory only if
write. v12 TRAIN; 3 seeds x 1500; NOT formal T2b/T3a; not 6.8M.
"""
import json, math, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import (load_v12_train_cards, T_TEXT_CONTEXT, T_IMAGE_CONTEXT,
    T_SPECIAL, T_VIDEO_RESERVED, TAG_TEXT, TAG_IMAGE, TAG_VIDEO, EOS, MW, MK, MV, MQ,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY, MEMORY_LO,
    VALUE_POOL, PAD, T_PAD, TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_gate_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]
VIDEO_BLOCK_LEN = 64


def build_gate_episode(cards, idx, phase, seed, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    vc = cards["video_cards"][idx % len(cards["video_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]; tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]; it += [0] * (IMAGE_BLOCK_LEN - len(it))
    vt = [int(t) & 3 for t in vc.get("tokens", [])][:VIDEO_BLOCK_LEN]; vt += [0] * (VIDEO_BLOCK_LEN - len(vt))
    k = rng.randrange(0, 128)                    # same key twice: first write, second duplicate skip
    v1, v2 = rng.sample(VALUE_POOL, 2)
    ids, types = [TAG_TEXT], [T_SPECIAL]
    ids += tb; types += [T_TEXT_CONTEXT] * len(tb)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_IMAGE); types.append(T_SPECIAL)
    ids += [261 + t for t in it]; types += [T_IMAGE_CONTEXT] * len(it)
    ids.append(EOS); types.append(T_SPECIAL)
    ids.append(TAG_VIDEO); types.append(T_SPECIAL)
    ids += [VIDEO_LO + t for t in vt]; types += [T_VIDEO_RESERVED] * len(vt)
    ids.append(EOS); types.append(T_SPECIAL)
    write_pos, key_tg, val_tg, gate_tg, mem_key_pos, mem_val_pos = [], [], [], [], [], []
    for j, (kk, vv, gt) in enumerate([(k, v1, 1), (k, v2, 0)]):
        ids += [MW, MK, kk, MV, vv]
        types += [T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_VALUE]
        write_pos.append(len(ids) - 1); key_tg.append(kk); val_tg.append(vv - MEMORY_LO); gate_tg.append(gt)
        ids += [MW, MK]; types += [T_MEMORY_WRITE, T_MEMORY_KEY]
        mem_key_pos.append(len(ids) - 1); ids.append(PAD); types.append(T_MEMORY_KEY)
        ids += [MV]; types += [T_MEMORY_VALUE]
        mem_val_pos.append(len(ids) - 1); ids.append(PAD); types.append(T_MEMORY_VALUE)
    ids.append(MQ); types.append(T_MEMORY_QUERY); ids.append(k); types.append(T_MEMORY_QUERY)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    target_ids[-1] = v1; loss_mask[-1] = True
    return {"phase": phase, "idx": idx, "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long),
            "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "write_positions": torch.tensor(write_pos, dtype=torch.long),
            "key_targets": torch.tensor(key_tg, dtype=torch.long),
            "value_targets": torch.tensor(val_tg, dtype=torch.long),
            "gate_targets": torch.tensor(gate_tg, dtype=torch.long),
            "mem_key_positions": torch.tensor(mem_key_pos, dtype=torch.long),
            "mem_value_positions": torch.tensor(mem_val_pos, dtype=torch.long)}


class T3AGateCar(T3AFactHiddenCar):
    def __init__(self):
        super().__init__()
        self.gate_head = nn.Linear(self.d, 2)

    def run(self, ep, control="full"):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        h1 = self.backbone_h(ids, types, pos, type_zero=False)
        wp = ep["write_positions"]
        key_logits = self.key_head(h1[wp]); val_logits = self.value_head(h1[wp])
        key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
        gate_logits = self.gate_head(h1[wp]); gate_pred = gate_logits.argmax(-1)
        ids2 = ids.clone(); types2 = types.clone()
        written = []
        for i in range(wp.numel()):
            if int(gate_pred[i]) == 1:
                ids2[ep["mem_key_positions"][i]] = key_pred[i]
                ids2[ep["mem_value_positions"][i]] = MEMORY_LO + val_pred[i]
                written.append((key_pred[i], MEMORY_LO + val_pred[i]))
        if written:
            w = torch.stack([torch.stack([a, b]) for a, b in written]).flatten()
            self.mem_field = w.detach().clone()
        else:
            self.mem_field = torch.zeros(0, dtype=torch.long)
        for p in wp.tolist():
            ids2[p - 4:p + 1] = PAD; types2[p - 4:p + 1] = T_PAD
        if control == "no_memory":
            ids2[ep["mem_key_positions"]] = PAD; ids2[ep["mem_value_positions"]] = PAD
        elif control == "corrupt":
            idx = ep["mem_value_positions"]; ids2[idx] = torch.roll(ids2[idx].clone(), 1)
        elif control == "no_type":
            types2.zero_()
        h2 = self.backbone_h(ids2, types2, pos, type_zero=False)
        n = int(self.mem_field.numel())
        if n >= 2:
            mem_pos = torch.arange(n)
            read = self.reader(h2[-1:, :], h2[:n].unsqueeze(0))[0]
            ek = self.embed(self.mem_field[0::2]); ev = self.embed(self.mem_field[1::2])
            alpha = torch.softmax((h2[-1:] @ ek.t()) / math.sqrt(self.d), dim=-1)
            gated = (alpha @ ev)[0]
            last = h2[-1] + read + gated + h2[-1] @ self.fast + h2[-1] @ self.slow
        else:
            last = h2[-1]
        logits2 = self.head(h2)
        logits2 = torch.cat([logits2[:-1], self.head(last.unsqueeze(0))], dim=0)
        key_loss = F.cross_entropy(key_logits, ep["key_targets"])
        val_loss = F.cross_entropy(val_logits, ep["value_targets"])
        gate_loss = F.cross_entropy(gate_logits, ep["gate_targets"])
        mask = ep["loss_mask"]
        qloss = F.cross_entropy(logits2[mask], ep["target_ids"][mask])
        return {"logits": logits2, "key_loss": key_loss, "value_loss": val_loss,
                "gate_loss": gate_loss, "query_loss": qloss,
                "write_loss": key_loss + val_loss + 0.5 * gate_loss,
                "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
                "value_acc": float((val_pred == ep["value_targets"]).float().mean()),
                "gate_acc": float((gate_pred == ep["gate_targets"]).float().mean())}


def eval_gate(model, cards, seed, phase, control="full", n=10):
    model.eval(); ok = total = 0; gok = 0; gt = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_gate_episode(cards, 1000 + i, phase, seed)
            out = model.run(ep, control=control)
            m = ep["loss_mask"]
            ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum()); total += 1
            gok += int(out["gate_acc"] * ep["gate_targets"].numel()); gt += ep["gate_targets"].numel()
    return round(ok / max(1, total), 4), round(gok / max(1, gt), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a fact-hidden + T2b-style write/skip gate (duplicate fact; no explicit cue); v12 TRAIN; 3 seeds x 1500; NOT formal T2b/T3a",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AGateCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_gate_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ph: eval_gate(model, cards, seed, ph, "full", 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "readback": {ph: accs[ph][0] for ph in accs},
                            "gate_acc": {ph: accs[ph][1] for ph in accs}})
        print("SEED", seed, "readback", {ph: accs[ph][0] for ph in accs}, "gate", {ph: accs[ph][1] for ph in accs}, flush=True)
    res["mean"] = {ph: round(sum(r["readback"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_gate"] = {ph: round(sum(r["gate_acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_readback": res["mean"], "mean_gate": res["mean_gate"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
