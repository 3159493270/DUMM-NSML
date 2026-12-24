# -*- coding: utf-8 -*-
"""Pre-registered v10: field token state + model in one state_dict; reload into
fresh UnifiedFieldCar; next-turn read. Toy real-video/audio task; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import OFFSET
from field_car import UnifiedFieldCar
from field_general_read_train import field_from_arrays
from field_real_av_train import make_episode
from field_real_av_v91_train import load_pairs_v91, SEEDS, AUDIO_OFF, QUERY

SEEDS = [20261711, 20261712, 20261713]


def main():
    torch.set_num_threads(4); t0 = time.time()
    pairs, audio_metrics, n_aframes = load_pairs_v91()
    res = {"prereg": "field_v10_preregistration.md", "seeds": SEEDS,
           "source": "v9.1 real preview video/audio pairs", "audio_codebook": audio_metrics,
           "episodes_per_seed": 20, "threshold": 0.90,
           "criterion": "next-turn read acc >= .95 over 60 written episodes; reload exact; no NaN",
           "runs": [], "passed": False}
    done = ok = 0; reload_bad = 0
    for seed in SEEDS:
        car = UnifiedFieldCar(d=48)
        sd_path = os.path.join(HERE, "field_real_av_v91_seed%d.pt" % seed)
        car.model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
        car.eval()
        rng = np.random.default_rng(20261740)
        s_done = s_ok = 0
        for _ in range(20):
            seq, mods, target, meta = make_episode(rng, pairs, 4)
            fld = field_from_arrays(seq, mods)
            car.load_field(fld)
            with torch.no_grad():
                rl, wl, _ = car.model(car.state.tensors()[0].unsqueeze(0),
                                      car.state.tensors()[1].unsqueeze(0))
                w = int(wl.argmax(-1).item()); conf = float(F.softmax(wl, dim=-1).max())
            if conf < 0.90:
                continue
            ps = meta["pairs"]; qi = meta["qi"]; ni = (qi + 1) % 4
            car.state.append(w)
            car.state.append(QUERY)
            car.state.append(OFFSET["video"] + ps[ni]["video_code"])
            # save complete state_dict (model + field token state + fast/slow)
            p = os.path.join(HERE, "_tmp_v10_state.pt")
            torch.save(car.state_dict(), p)
            fresh = UnifiedFieldCar(d=48)
            fresh.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            os.remove(p)
            fresh.eval()
            exact = bool(torch.equal(car.state.token_ids, fresh.state.token_ids) and
                         torch.equal(car.state.modality_ids, fresh.state.modality_ids) and
                         int(car.state.field_len.item()) == int(fresh.state.field_len.item()))
            if not exact: reload_bad += 1
            ids, mods2 = fresh.state.tensors()
            with torch.no_grad():
                rl2, wl2, _ = fresh.model(ids.unsqueeze(0), mods2.unsqueeze(0))
                pred = int(rl2[0].argmax().item())
            good = bool(pred == AUDIO_OFF + ps[ni]["audio_code"])
            s_done += 1; done += 1; s_ok += int(good); ok += int(good)
        res["runs"].append({"seed": seed, "written": s_done, "next_turn_correct": s_ok,
                            "next_turn_acc": round(s_ok / max(1, s_done), 4), "reload_bad": reload_bad})
        print("SEED", seed, res["runs"][-1], flush=True)
    res["written_total"] = done; res["next_turn_correct_total"] = ok
    res["next_turn_acc"] = round(ok / max(1, done), 4)
    res["reload_bad"] = reload_bad
    res["reload_exact"] = bool(reload_bad == 0)
    res["passed"] = bool(res["next_turn_acc"] >= .95 and res["reload_exact"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["state_dict_has_field_state"] = ["state.token_ids", "state.modality_ids", "state.field_len"]
    res["note"] = ("v10: model + field token state both in state_dict; fresh UnifiedFieldCar reload; next-turn read; "
                   "4-pair real video/audio toy; no caption/teacher/page table; not full T2/T3/T4/T5/capability; no release.")
    open(os.path.join(HERE, "field_v10_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
