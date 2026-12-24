# -*- coding: utf-8 -*-
"""t3a_v5_facthidden_car.py — T3a car with facts hidden at query time.
First pass sees facts and generates memory key/value; second pass hides the
whole fact block (PAD) and keeps only memory + query; query must rely on memory.
Includes full/no_memory/corrupt/no_type controls; v12 TRAIN; 3 seeds x 1500;
NOT formal T3a/T3; not 6.8M.
"""
import json, math, os, random, time, torch
import torch.nn.functional as F
from t3a_v5_gated_fastslow_car import T3AGatedFastSlowCar
from t3a_v5_video_car import build_video_episode, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards, PAD, T_PAD, MEMORY_LO
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_facthidden_formal_results.json")
SEEDS = [20261261, 20261262, 20261263]
T2_SEEDS = [20261271, 20261272, 20261273]


class T3AFactHiddenCar(T3AGatedFastSlowCar):
    def __init__(self):
        super().__init__()
        self.register_buffer("mem_field", torch.zeros(0, dtype=torch.long))

    def run(self, ep, control="full"):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        h1 = self.backbone_h(ids, types, pos, type_zero=False)
        wp = ep["write_positions"]
        key_logits = self.key_head(h1[wp]); val_logits = self.value_head(h1[wp])
        key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
        ids2 = ids.clone(); types2 = types.clone()
        ids2[ep["mem_key_positions"]] = key_pred
        ids2[ep["mem_value_positions"]] = MEMORY_LO + val_pred
        self.mem_field = torch.stack([key_pred, MEMORY_LO + val_pred], dim=1).flatten().detach()
        # hide fact blocks in query pass: facts are 5 tokens ending at write_positions
        for p in wp.tolist():
            ids2[p - 4:p + 1] = PAD
            types2[p - 4:p + 1] = T_PAD
        if control == "no_memory":
            ids2[ep["mem_key_positions"]] = PAD
            ids2[ep["mem_value_positions"]] = PAD
        elif control == "corrupt":
            idx = ep["mem_value_positions"]
            ids2[idx] = torch.roll(ids2[idx].clone(), 1)
        elif control == "no_type":
            types2.zero_()
        h2 = self.backbone_h(ids2, types2, pos, type_zero=False)
        mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0).to(ids.device)
        read = self.reader(h2[-1:, :], h2[mem_pos].unsqueeze(0))[0]
        ek = self.embed(ids2[ep["mem_key_positions"]]); ev = self.embed(ids2[ep["mem_value_positions"]])
        alpha = torch.softmax((h2[-1:] @ ek.t()) / math.sqrt(self.d), dim=-1)
        gated = (alpha @ ev)[0]
        Fm = ev.t() @ ek
        if self.training:
            with torch.no_grad():
                self.fast.mul_(0.95).add_(0.05 * Fm / (Fm.norm() + 1e-6))
        last = h2[-1] + read + gated + h2[-1] @ self.fast + h2[-1] @ self.slow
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


def eval_write_acc(model, cards, seed, phase, n=10):
    model.eval(); kacc = vacc = 0.0; total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_video_episode(cards, 1000 + i, phase, seed)
            out = model.run(ep, control="full")
            kacc += float(out["key_acc"]); vacc += float(out["value_acc"]); total += 1
    return round(kacc / max(1, total), 4), round(vacc / max(1, total), 4)


def eval_control(model, cards, seed, phase, control, n=10):
    model.eval(); ok = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_video_episode(cards, 1000 + i, phase, seed)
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


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a fact-hidden formal fresh-seed replication; v12 TRAIN only (same source); 3 new seeds x 1500; full/no_memory/corrupt/no_type; NOT full T3 (no audio/new source/T4/T5/6.8M)",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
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
            ep = build_video_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ctrl: {ph: eval_control(model, cards, seed, ph, ctrl, 10) for ph in ("A", "B", "C")}
                for ctrl in ("full", "no_memory", "corrupt", "no_type")}
        wacc = {ph: dict(zip(("key", "value"), eval_write_acc(model, cards, seed, ph, 10)))
                for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "acc": accs, "write_acc": wacc})
        print("SEED", seed, "full", accs["full"], "no_mem", accs["no_memory"], "corrupt", accs["corrupt"], "no_type", accs["no_type"], "write", wacc, flush=True)
    res["mean"] = {ctrl: {ph: round(sum(r["acc"][ctrl][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")} for ctrl in ("full", "no_memory", "corrupt", "no_type")}
    res["mean_write"] = {ph: {k: round(sum(r["write_acc"][ph][k] for r in res["runs"]) / len(res["runs"]), 4)
                               for k in ("key", "value")} for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean": res["mean"], "mean_write": res["mean_write"],
                                "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
