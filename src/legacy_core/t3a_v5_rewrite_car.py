# -*- coding: utf-8 -*-
"""t3a_v5_rewrite_car.py — fact-hidden T3a car + T2c-style swap-fault feedback rewrite.
Simplified toy: after swap-fault, feedback gives query key + wrong token +
partner slot (error-location); rewrite_head predicts corrected value from
[qk, wrong, partner] embeddings; no correct value in feedback; memory rewritten
then queried. v12 TRAIN; 3 seeds x 1500; NOT formal T2c/T3a; not 6.8M.
"""
import json, math, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import build_video_episode, load_video_cards
from t3a_shared_field_pilot import (load_v12_train_cards, PAD, T_PAD, MEMORY_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_rewrite_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


class T3ARewriteCar(T3AFactHiddenCar):
    def __init__(self):
        super().__init__()
        self.rewrite_head = nn.Linear(3 * self.d, VAL_N)

    def run_rewrite(self, ep, no_rewrite=False, force_true=False, use_gt=False, without_feedback=False):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        h1 = self.backbone_h(ids, types, pos, type_zero=False)
        wp = ep["write_positions"]
        key_logits = self.key_head(h1[wp - 2]); val_logits = self.value_head(h1[wp])
        key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
        if use_gt:
            keys = ep["key_targets"]
            vals = MEMORY_LO + ep["value_targets"]
            # keep diagnostics meaningful
            key_pred = keys.clone(); val_pred = ep["value_targets"].clone()
        else:
            keys = key_pred
            vals = MEMORY_LO + val_pred
        # swap-fault: 4-slot car swaps (0,1) and (2,3); 2-slot fallback is (0,1)
        perm = [1, 0, 3, 2] if len(vals) == 4 else [1, 0]
        vals_sw = vals[perm]                           # wrong memory
        ids2 = ids.clone(); types2 = types.clone()
        ids2[ep["mem_key_positions"]] = keys
        ids2[ep["mem_value_positions"]] = vals_sw       # wrong memory
        self.mem_field = torch.stack([keys, vals_sw], dim=1).flatten().detach()
        for p in wp.tolist():
            ids2[p - 4:p + 1] = PAD; types2[p - 4:p + 1] = T_PAD  # hide facts at query
        h2 = self.backbone_h(ids2, types2, pos, type_zero=False)
        mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0)
        read = self.reader(h2[-1:, :], h2[mem_pos].unsqueeze(0))[0]
        ek = self.embed(ids2[ep["mem_key_positions"]]); ev = self.embed(ids2[ep["mem_value_positions"]])
        alpha = torch.softmax((h2[-1:] @ ek.t()) / math.sqrt(self.d), dim=-1)
        gated = (alpha @ ev)[0]
        last = h2[-1] + read + gated + h2[-1] @ self.fast + h2[-1] @ self.slow
        logits2 = self.head(h2)
        logits2 = torch.cat([logits2[:-1], self.head(last.unsqueeze(0))], dim=0)
        # feedback: query key + wrong token + partner slot (error-location); no correct value
        qk = ep["input_ids"][-1]
        idxs = (keys == qk).nonzero(as_tuple=False).flatten()
        idx = int(idxs[0]) if idxs.numel() else 0
        wrong = vals_sw[idx]
        partner = idx ^ 1
        fb = torch.cat([self.embed(qk), self.embed(wrong), self.embed(vals_sw[partner])], dim=-1)
        fb_nofb = torch.cat([self.embed(qk), self.embed(wrong), torch.zeros_like(self.embed(vals_sw[partner]))], dim=-1)
        rewrite_logits = self.rewrite_head(fb_nofb if without_feedback else fb)
        rewrite_pred = int(rewrite_logits.argmax())
        true_idx = int(torch.where(ep["key_targets"] == qk)[0][0]) if (ep["key_targets"] == qk).any() else 0
        # feedback target is the ground-truth fact value, not the (possibly wrong) write-head prediction
        true_val = int(MEMORY_LO + ep["value_targets"][true_idx])
        # rewrite memory slot, then query again
        if no_rewrite:
            ids3 = ids2.clone()
        elif force_true:
            ids3 = ids2.clone()
            ids3[ep["mem_value_positions"][idx]] = true_val
        else:
            ids3 = ids2.clone()
            ids3[ep["mem_value_positions"][idx]] = MEMORY_LO + rewrite_pred
        h3 = self.backbone_h(ids3, types2, pos, type_zero=False)
        read3 = self.reader(h3[-1:, :], h3[mem_pos].unsqueeze(0))[0]
        ek3 = self.embed(ids3[ep["mem_key_positions"]]); ev3 = self.embed(ids3[ep["mem_value_positions"]])
        alpha3 = torch.softmax((h3[-1:] @ ek3.t()) / math.sqrt(self.d), dim=-1)
        gated3 = (alpha3 @ ev3)[0]
        last3 = h3[-1] + read3 + gated3 + h3[-1] @ self.fast + h3[-1] @ self.slow
        logits3 = self.head(h3)
        logits3 = torch.cat([logits3[:-1], self.head(last3.unsqueeze(0))], dim=0)
        mask = ep["loss_mask"]
        qb = F.cross_entropy(logits2[mask], ep["target_ids"][mask])
        qa = F.cross_entropy(logits3[mask], ep["target_ids"][mask])
        rw = F.cross_entropy(rewrite_logits[None], torch.tensor([true_val - MEMORY_LO]))
        return {"logits3": logits3, "query_before": qb, "query_after": qa, "rewrite_loss": rw,
                "key_loss": F.cross_entropy(key_logits, ep["key_targets"]),
                "value_loss": F.cross_entropy(val_logits, ep["value_targets"]),
                "rewrite_correct": int(MEMORY_LO + rewrite_pred == true_val),
                "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
                "value_acc": float((val_pred == ep["value_targets"]).float().mean()),
                "query_before_acc": float((logits2[mask].argmax(-1) == ep["target_ids"][mask]).float().mean()),
                "query_after_acc": float((logits3[mask].argmax(-1) == ep["target_ids"][mask]).float().mean())}


def eval_rw(model, cards, seed, phase, n=10):
    model.eval(); acc = rw = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_video_episode(cards, 1000 + i, phase, seed, slots=4)
            out = model.run_rewrite(ep)
            acc += int(out["query_after_acc"] * float(ep["loss_mask"].sum())); total += 1
            rw += int(out["rewrite_correct"])
    return round(acc / max(1, total), 4), round(rw / max(1, total), 4)


def eval_controls(model, cards, seed, phase, n=10):
    """Query-after under four post-hoc paths; same trained model, no gradient."""
    model.eval(); out = {k: 0.0 for k in ("model", "no_rewrite", "without_feedback", "script")}
    total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_video_episode(cards, 1000 + i, phase, seed, slots=4)
            total += 1
            for k, kw in (("model", {}), ("no_rewrite", {"no_rewrite": True}),
                          ("without_feedback", {"without_feedback": True}),
                          ("script", {"force_true": True})):
                o = model.run_rewrite(ep, **kw)
                out[k] += float(o["query_after_acc"])
    return {k: round(v / max(1, total), 4) for k, v in out.items()}


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a fact-hidden toy + T2c swap-fault feedback rewrite (qk+wrong+partner emb -> value); key/value heads supervised on the T3a field; v12 TRAIN; 3 seeds x 1500; NOT formal T2c/T3a",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3ARewriteCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        # T2c: supervise key/value heads on the T3a field (they do not transfer frozen from T2a),
        # and train the feedback rewrite head; no value/rewrite is scripted.
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_video_episode(cards, (step // 3 + seed) % 200, ph, seed, slots=4)
            out = model.run_rewrite(ep)
            # Do NOT train on query_before: it would teach slow/query to answer the true value
            # even with swapped memory (making no_rewrite a false control).
            loss = (out["query_after"] + 0.5 * out["rewrite_loss"]
                    + 0.5 * out["key_loss"] + 0.5 * out["value_loss"])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ph: eval_rw(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        ctrls = {ph: eval_controls(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "acc": {ph: accs[ph][0] for ph in accs},
                            "rewrite_correct": {ph: accs[ph][1] for ph in accs},
                            "controls": ctrls})
        print("SEED", seed, "acc", {ph: accs[ph][0] for ph in accs}, "rw", {ph: accs[ph][1] for ph in accs},
              "ctrl", {ph: ctrls[ph] for ph in ctrls}, flush=True)
    res["mean"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_rw"] = {ph: round(sum(r["rewrite_correct"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["mean_controls"] = {ph: {k: round(sum(r["controls"][ph][k] for r in res["runs"]) / len(res["runs"]), 4)
                                 for k in ("model", "no_rewrite", "without_feedback", "script")}
                            for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean": res["mean"], "mean_rw": res["mean_rw"],
                                "mean_controls": res["mean_controls"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
