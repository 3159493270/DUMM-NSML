# -*- coding: utf-8 -*-
"""Pre-registered v13: in-place overwrite/correction of one value token in the
same field, then read; save/reload state_dict and read again. No training; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import OFFSET
from field_car import UnifiedFieldCar
from field_general_read_train import field_from_arrays
from field_v12_train import load_pairs_k32, make_episode, SEEDS as V12_SEEDS

SEEDS = [20261901, 20261902, 20261903]
AUDIO_OFF = OFFSET["audio"]


def main():
    torch.set_num_threads(4); t0 = time.time()
    pairs, audio_metrics = load_pairs_k32()
    res = {"prereg": "field_v13_preregistration.md", "seeds": SEEDS,
           "source": "v12 real video/audio K=32 pairs", "episodes_per_seed": 20,
           "criterion": "overwrite read_acc >= .95; reload exact; reloaded read_acc >= .95",
           "runs": [], "passed": False}
    total = ok = reload_bad = reloaded_ok = 0
    for seed in SEEDS:
        car = UnifiedFieldCar(d=48)
        sd_path = os.path.join(HERE, "field_v12_seed%d.pt" % seed)
        car.model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True)); car.eval()
        rng = np.random.default_rng(20262040 + (seed % 100))
        done = good = rgood = 0
        for _ in range(20):
            seq, mods, target, meta = make_episode(rng, pairs, 8)
            fld = field_from_arrays(seq, mods); car.load_field(fld)
            # overwrite the pair that the query actually asks for
            i = int(meta["qi"]); vpos = 2 * i + 1
            old_tid = int(car.state.token_ids[vpos].item())
            old_code = old_tid - AUDIO_OFF
            new_code = int((old_code + 1 + rng.integers(0, 31)) % 32)
            if new_code == old_code: new_code = (new_code + 1) % 32
            new_tid = AUDIO_OFF + new_code
            # in-place overwrite the value token; same field, no page/append
            car.state.token_ids[vpos] = new_tid
            with torch.no_grad():
                rl, wl, attn = car.logits()
                pred = int(rl[0].argmax().item())
            good += int(pred == new_tid)
            # save model+field state, fresh reload, read again
            tmp = os.path.join(HERE, "_tmp_v13_state.pt")
            torch.save(car.state_dict(), tmp)
            fresh = UnifiedFieldCar(d=48)
            fresh.load_state_dict(torch.load(tmp, map_location="cpu", weights_only=True)); fresh.eval()
            os.remove(tmp)
            exact = bool(torch.equal(car.state.token_ids, fresh.state.token_ids) and
                         torch.equal(car.state.modality_ids, fresh.state.modality_ids) and
                         int(car.state.field_len.item()) == int(fresh.state.field_len.item()))
            if not exact: reload_bad += 1
            with torch.no_grad():
                rl2, wl2, _ = fresh.logits()
                pred2 = int(rl2[0].argmax().item())
            rgood += int(pred2 == new_tid)
            done += 1; total += 1; ok += int(pred == new_tid); reloaded_ok += int(pred2 == new_tid)
        res["runs"].append({"seed": seed, "episodes": done, "overwrite_read_ok": good,
                            "overwrite_read_acc": round(good / max(1, done), 4),
                            "reloaded_read_ok": rgood,
                            "reloaded_read_acc": round(rgood / max(1, done), 4)})
        print("SEED", res["runs"][-1], flush=True)
    res["total"] = total; res["overwrite_correct"] = ok; res["reloaded_correct"] = reloaded_ok
    res["overwrite_acc"] = round(ok / max(1, total), 4)
    res["reloaded_acc"] = round(reloaded_ok / max(1, total), 4)
    res["reload_bad"] = reload_bad; res["reload_exact"] = bool(reload_bad == 0)
    res["passed"] = bool(res["overwrite_acc"] >= .95 and res["reloaded_acc"] >= .95 and res["reload_exact"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v13 in-place value overwrite + state_dict reload in one flat field; v12 real video/audio toy; "
                   "one-token correction, not a learned write gate/full T2/T3/T4/T5/capability; no release.")
    res["bugfix_note"] = ("An earlier run overwrote a random pair but queried meta['qi'] (wrong pair), giving 11/60; "
                          "fixed to overwrite meta['qi']; old result preserved as field_v13_results_buggy_wrong_pair.json.")
    open(os.path.join(HERE, "field_v13_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
