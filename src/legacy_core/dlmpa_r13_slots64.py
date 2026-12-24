# -*- coding: utf-8 -*-
"""DLMPA-R13: fixed-slot memory capacity test K=64 on the R10 raw-asset task.
Reuses R12 SlotModel/training/eval; only K changes 16 -> 64; no fast ΔW.
Pre-registered: DLMPA-R13-预注册-20261221.md. Diagnostic; not full architecture proof."""
import json, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r12_slots as R12

OUT = os.path.join(HERE, "dlmpa_r13_results.json")
SEEDS = [20261221, 20261222, 20261223]
R12.K = 64


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R13 fixed-slot K=64 memory, slot only, R10 raw-asset task; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R13-预注册-20261221.md", "device": str(device), "K": 64,
           "steps": R12.STEPS, "batch": R12.BATCH, "lr": R12.LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = R12.train_one("slot", s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
