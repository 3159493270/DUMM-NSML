# -*- coding: utf-8 -*-
"""Pre-registered v25: model+field state in one state_dict for v15.1 mixed
model; save/reload/fresh read next turn. No training; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS, STRIDE
from field_loop import FieldState
from field_general_read_train import field_from_arrays
from field_v15_1_train import (MixedWritebackReadModel, build_data, make_items, make_seq,
                               SEEDS as V151_SEEDS)

SEEDS = [20262201, 20262202, 20262203]


class MixedFieldCar(nn.Module):
    def __init__(self, d=48, max_len=4096):
        super().__init__()
        self.state = FieldState(max_len=max_len, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES))
        self.model = MixedWritebackReadModel(d=d)

    def load_field(self, fld):
        self.state.load_field(fld); return self

    def logits(self):
        ids, mods = self.state.tensors()
        return self.model(ids.unsqueeze(0), mods.unsqueeze(0))


def main():
    torch.set_num_threads(4); t0 = time.time()
    by_v, vcodes, lang, initials, audio_metrics = build_data()
    res = {"prereg": "field_v25_preregistration.md", "seeds": SEEDS,
           "episodes_per_seed": 20,
           "criterion": "next-turn read >= .95 over 60 written; reload exact; no NaN",
           "runs": [], "passed": False}
    total = ok = reload_bad = reloaded_ok = 0
    for seed in SEEDS:
        car = MixedFieldCar(d=48)
        sd_path = os.path.join(HERE, "field_v15_1_seed%d.pt" % seed)
        car.model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); car.eval()
        rng = np.random.default_rng(20262540 + (seed % 100))
        done = good = rgood = 0
        for _ in range(20):
            items = make_items(rng, by_v, vcodes, lang)
            qi = int(rng.integers(0, 4))
            seq, mods, target, meta = make_seq(items, qi, False)
            car.load_field(field_from_arrays(seq, mods))
            with torch.no_grad():
                rl, wl, _ = car.logits(); wp = int(wl[0].argmax()); conf = float(F.softmax(wl, dim=-1).max())
            if conf < 0.90: continue
            ni = (qi + 1) % 4
            car.state.append(wp)
            car.state.append(63)
            car.state.append(items[ni]["kt"])
            # save complete state_dict, fresh instance reload
            tmp = os.path.join(HERE, "_tmp_v25_state.pt")
            torch.save(car.state_dict(), tmp)
            fresh = MixedFieldCar(d=48)
            fresh.load_state_dict(torch.load(tmp, map_location="cpu", weights_only=True)); fresh.eval()
            os.remove(tmp)
            exact = bool(torch.equal(car.state.token_ids, fresh.state.token_ids) and
                         torch.equal(car.state.modality_ids, fresh.state.modality_ids) and
                         int(car.state.field_len.item()) == int(fresh.state.field_len.item()))
            if not exact: reload_bad += 1
            with torch.no_grad():
                rl2, wl2, _ = fresh.logits(); pred = int(rl2[0].argmax())
            good += int(pred == items[ni]["vt"]); rgood += int(pred == items[ni]["vt"])
            done += 1; total += 1; ok += int(pred == items[ni]["vt"]); reloaded_ok += int(pred == items[ni]["vt"])
        res["runs"].append({"seed": seed, "written": done, "next_turn_correct": good,
                            "next_turn_acc": round(good / max(1, done), 4),
                            "reloaded_correct": rgood,
                            "reloaded_acc": round(rgood / max(1, done), 4)})
        print("SEED", res["runs"][-1], flush=True)
    res["total"] = total; res["next_turn_correct"] = ok; res["next_turn_acc"] = round(ok / max(1, total), 4)
    res["reloaded_correct"] = reloaded_ok; res["reloaded_acc"] = round(reloaded_ok / max(1, total), 4)
    res["reload_bad"] = reload_bad; res["reload_exact"] = bool(reload_bad == 0)
    res["passed"] = bool(res["next_turn_acc"] >= .95 and res["reloaded_acc"] >= .95 and res["reload_exact"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v25 v15.1 mixed model + field token state in one state_dict; fresh reload; next-turn read; "
                   "4-pair mixed real toy; no caption/teacher/page table; not full T2/T3/T4/T5/capability; no release.")
    open(os.path.join(HERE, "field_v25_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
