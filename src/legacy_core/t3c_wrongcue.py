# -*- coding: utf-8 -*-
"""T3c-SS: explicit tag pointer + self-supervised pointer CE whose label is
computed from the input itself: the block whose tag token equals the cue tag.
No external block_idx label is used in the loss. 3 seeds x 1500; 2 layers; toy."""
import json, os, random, time, torch
import torch.nn.functional as F
from t3h_pointer_teacher import build_all
from t3h_pointer_ce_only import T3HP2
from t3a_v5_audio_formal import load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import (load_v12_train_cards, PAD, T_PAD, MEMORY_LO,
                                    TAG_TEXT, TAG_IMAGE, TAG_VIDEO, TAG_MUSIC)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3c_self_pointer_wrongcue_results.json")
CUE_TAGS = [TAG_TEXT, TAG_IMAGE, TAG_VIDEO, TAG_MUSIC]
SEEDS = [20262041, 20262042, 20262043]
T2_SEEDS = [20262051, 20262052, 20262053]


class T3SS(T3HP2):
    def run(self, ep, control="full"):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        # Self-supervised pointer target: block tag equal to cue tag (both in input).
        cue_id = ids[-1]
        tag_ids = ids[ep["block_tag_positions"]]
        pidx = (tag_ids == cue_id).float().argmax()
        h1 = self.backbone_h(ids, types, pos, type_zero=False)
        wp = ep["write_positions"]
        key_logits = self.key_head(h1[wp]); val_logits = self.value_head(h1[wp])
        key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
        ids2 = ids.clone(); types2 = types.clone()
        ids2[ep["mem_key_positions"]] = key_pred
        ids2[ep["mem_value_positions"]] = MEMORY_LO + val_pred
        self.mem_field = torch.stack([key_pred, MEMORY_LO + val_pred], dim=1).flatten().detach()
        for p in wp.tolist():
            ids2[p - 4:p + 1] = PAD
            types2[p - 4:p + 1] = T_PAD
        h2 = self.backbone_h(ids2, types2, pos, type_zero=False)
        tag_h = h2[ep["block_tag_positions"]]
        q = self.cue_proj(h2[-1]); k = self.tag_proj(tag_h)
        pointer_logits = (q @ k.t()) / (self.d ** 0.5)
        p = torch.softmax(pointer_logits, dim=-1)
        block_feat = p @ h2[ep["block_end_positions"]]
        class_logits = self.class_head(block_feat)
        key_loss = F.cross_entropy(key_logits, ep["key_targets"])
        val_loss = F.cross_entropy(val_logits, ep["value_targets"])
        qloss = F.cross_entropy(class_logits.unsqueeze(0), ep["target_ids"][-1:])
        return {"class_logits": class_logits, "key_loss": key_loss, "value_loss": val_loss,
                "query_loss": qloss, "write_loss": key_loss + val_loss,
                "pointer_logits": pointer_logits, "pointer_soft": p.detach(), "pidx": pidx,
                "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
                "value_acc": float((val_pred == ep["value_targets"]).float().mean())}


def eval_all(model, cards, seed, phase, mode="full", n_per=8):
    model.eval(); acc = {}; pok = 0; ptotal = 0; kw = vw = 0.0; total_n = 0
    with torch.no_grad():
        for mod in range(4):
            ok = 0; total = 0
            for i in range(n_per):
                c = i % 4
                ep = build_all(cards, 3000 + i, phase, seed, modality=mod, cls=c)
                if mode == "no_cue":
                    ep["input_ids"][-1] = PAD
                    ep["type_ids"][-1] = T_PAD
                elif mode == "wrong_cue":
                    ep["input_ids"][-1] = CUE_TAGS[(mod + 1) % 4]
                out = model.run(ep, control="full")
                ok += int(out["class_logits"].argmax(-1) == ep["target_ids"][-1]); total += 1
                # diagnostic only; training never uses ep["block_idx"]
                pok += int(out["pointer_logits"].argmax(-1) == ep["block_idx"]); ptotal += 1
                kw += float(out["key_acc"]); vw += float(out["value_acc"]); total_n += 1
            acc[mod] = round(ok / max(1, total), 4)
    return acc, round(pok / max(1, ptotal), 4), round(kw / max(1, total_n), 4), round(vw / max(1, total_n), 4)


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3c-SS wrong-cue control: same self-supervised pointer model; evaluate full/no_cue/wrong_cue (cue replaced by a different modality tag, target unchanged); 3 seeds 20262041-43 x1500; toy; not full T3/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3SS()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_all(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep, control="full")
            loss = (out["query_loss"] + 1.0 * out["write_loss"]
                    + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        full = {ph: eval_all(model, cards, seed, ph, "full", 8) for ph in ("A", "B", "C")}
        nocue = {ph: eval_all(model, cards, seed, ph, "no_cue", 8) for ph in ("A", "B", "C")}
        wrong = {ph: eval_all(model, cards, seed, ph, "wrong_cue", 8) for ph in ("A", "B", "C")}
        row = {"seed": seed, "t2_seed": t2seed,
               "full": {ph: full[ph][0] for ph in full}, "no_cue": {ph: nocue[ph][0] for ph in nocue},
               "wrong_cue": {ph: wrong[ph][0] for ph in wrong},
               "pointer_acc": {ph: full[ph][1] for ph in full},
               "pointer_acc_no_cue": {ph: nocue[ph][1] for ph in nocue},
               "pointer_acc_wrong_cue": {ph: wrong[ph][1] for ph in wrong},
               "write_acc": {ph: [full[ph][2], full[ph][3]] for ph in full},
               "params": sum(p.numel() for p in model.parameters()),
               "state_has_fast_slow": "fast" in model.state_dict() and "slow" in model.state_dict()}
        res["runs"].append(row)
        print("SEED", seed, "full", row["full"], "no_cue", row["no_cue"], "wrong_cue", row["wrong_cue"],
              "ptr", row["pointer_acc"], "ptr_wrong", row["pointer_acc_wrong_cue"], flush=True)
    for key in ("full", "no_cue", "wrong_cue"):
        res["mean_" + key] = {ph: {m: round(sum(r[key][ph][m] for r in res["runs"]) / len(res["runs"]), 4)
                                    for m in range(4)} for ph in ("A", "B", "C")}
    for key in ("pointer_acc", "pointer_acc_no_cue", "pointer_acc_wrong_cue"):
        res["mean_" + key] = {ph: round(sum(r[key][ph] for r in res["runs"]) / len(res["runs"]), 4)
                              for ph in ("A", "B", "C")}
    res["passed_native"] = (all(all(v >= 0.70 for v in res["runs"][i]["full"][ph].values()) for i in range(3) for ph in ("A", "B", "C"))
                            and all(all(v <= 0.40 for v in res["runs"][i]["no_cue"][ph].values()) for i in range(3) for ph in ("A", "B", "C")))
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"full": res["mean_full"], "no_cue": res["mean_no_cue"],
                                "wrong_cue": res["mean_wrong_cue"],
                                "pointer_acc": res["mean_pointer_acc"],
                                "pointer_acc_no_cue": res["mean_pointer_acc_no_cue"],
                                "pointer_acc_wrong_cue": res["mean_pointer_acc_wrong_cue"],
                                "passed_native": res["passed_native"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
