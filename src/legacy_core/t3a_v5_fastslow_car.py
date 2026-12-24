# -*- coding: utf-8 -*-
"""t3a_v5_fastslow_car.py — T3a read car + fast/slow memory synapses (T4 step).
fast: nn.Parameter matrix updated online from generated memory outer products
(no optimizer); slow: nn.Parameter matrix trained by query loss (ΔW via opt).
No replay/grow-prune yet; NOT formal T3a/T4; not 6.8M.
"""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_v5_read_car import T3AReadCar
from t3a_v5_write_fact_car import build_fact_episode, eval_fact
from t3a_shared_field_pilot import load_v12_train_cards, MEMORY_LO
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_fastslow_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


class T3AFastSlowCar(T3AReadCar):
    def __init__(self):
        super().__init__()
        d = self.d
        self.fast = nn.Parameter(torch.zeros(d, d))   # online-updated fast synapse
        self.slow = nn.Parameter(torch.zeros(d, d))   # slow/consolidated synapse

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
        mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0).to(ids.device)
        read = self.reader(h2[-1:, :], h2[mem_pos].unsqueeze(0))[0]
        ek = self.embed(ids2[ep["mem_key_positions"]]); ev = self.embed(ids2[ep["mem_value_positions"]])
        Fm = ev.t() @ ek
        if self.training:
            with torch.no_grad():
                fn = Fm.norm()
                self.fast.mul_(0.95).add_(0.05 * Fm / (fn + 1e-6))  # online fast update
        qfast = h2[-1] @ self.fast
        qslow = h2[-1] @ self.slow
        last = h2[-1] + read + qfast + qslow
        logits2 = self.head(h2)
        logits2 = torch.cat([logits2[:-1], self.head(last.unsqueeze(0))], dim=0)
        key_loss = F.cross_entropy(key_logits, ep["key_targets"])
        val_loss = F.cross_entropy(val_logits, ep["value_targets"])
        mask = ep["loss_mask"]
        qloss = F.cross_entropy(logits2[mask], ep["target_ids"][mask])
        return {"logits": logits2, "key_loss": key_loss, "value_loss": val_loss,
                "query_loss": qloss, "write_loss": key_loss + val_loss,
                "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
                "value_acc": float((val_pred == ep["value_targets"]).float().mean())}


def main():
    t0 = time.time(); torch.set_num_threads(6); cards = load_v12_train_cards()
    res = {"note": "T3a read car + fast/slow nn.Parameter memory synapses; fast online from outer product, slow trained by query; no replay/grow-prune; v12 TRAIN; 3 seeds x 1500; NOT formal T3a/T4",
           "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AFastSlowCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        params = sum(p.numel() for p in model.parameters())
        # fast is not optimizer-updated; slow is
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_fact_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ph: eval_fact(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed, "params": params,
                            "acc": {ph: accs[ph][0] for ph in accs},
                            "key_acc": {ph: accs[ph][1] for ph in accs},
                            "value_acc": {ph: accs[ph][2] for ph in accs},
                            "fast_in_state_dict": "fast" in model.state_dict(),
                            "slow_in_state_dict": "slow" in model.state_dict(),
                            "fast_norm": round(float(model.fast.norm()), 3),
                            "slow_norm": round(float(model.slow.norm()), 3),
                            "field_in_state_dict": "field_ids" in model.state_dict(),
                            "t2_model_write": t2ev["accuracy"]["model_write"]})
        print("SEED", seed, "acc", {ph: accs[ph][0] for ph in accs},
              "key", {ph: accs[ph][1] for ph in accs},
              "val", {ph: accs[ph][2] for ph in accs}, flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "elapsed_s": res["elapsed_s"], "params": res["runs"][0]["params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
