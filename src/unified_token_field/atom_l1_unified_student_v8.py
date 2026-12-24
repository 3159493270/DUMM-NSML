# -*- coding: utf-8 -*-
"""Pre-registered L1 unified student v8: same shared CNN 7 heads; graphic
data doubled to 400/class; v7 schedule; standalone L1 student."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from atom_l1_unified_student import L1UnifiedStudent, build_data, evaluate, SEEDS
from atom_l1_graphic_primitives import render as graphic_render, CLASSES as GCLASSES


def make_graphic():
    rng = np.random.default_rng(20262880)
    xs, ys = [], []
    for ci, cls in enumerate(GCLASSES):
        for _ in range(400):
            xs.append(graphic_render(cls, rng)); ys.append(ci)
    x = torch.tensor(np.stack(xs)[:, None]); y = torch.tensor(ys)
    p = np.random.default_rng(20262880).permutation(len(x)); ntr = int(len(x) * .7)
    return x[p[:ntr]], y[p[:ntr]], x[p[ntr:]], y[p[ntr:]]


def main():
    torch.set_num_threads(4); t0 = time.time()
    digits, operators, language, graphic, names = build_data()
    graphic = make_graphic()
    res = {"prereg": "atom_l1_unified_student_v8_preregistration.md", "seeds": SEEDS,
           "model": "L1UnifiedStudent shared CNN + 7 heads (standalone; not unified field)",
           "epochs": 600, "extra_tasks": "v7: 4 base + 4 graphic + 1 tone",
           "graphic_data": "400/class, 2400 total, 1680 train / 720 holdout",
           "criterion": "digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90; every seed; no NaN",
           "v7_preserved": "atom_l1_unified_student_v7_results.json", "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = L1UnifiedStudent(); opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for ep in range(600):
            model.train()
            for task in range(9):
                if task == 0:
                    idx = torch.randint(0, len(digits[0]), (32,)); z = model(digits[0][idx]); loss = F.cross_entropy(z[0], digits[1][idx])
                elif task == 1:
                    idx = torch.randint(0, len(operators[0]), (32,)); z = model(operators[0][idx]); loss = F.cross_entropy(z[1], operators[1][idx])
                elif task == 2:
                    idx = torch.randint(0, len(language[0][0]), (32,)); z = model(language[0][0][idx])
                    loss = sum(F.cross_entropy(z[2 + k], language[0][1][k][idx]) for k in range(4))
                elif task in (3, 4, 5, 6, 7):
                    idx = torch.randint(0, len(graphic[0]), (32,)); z = model(graphic[0][idx]); loss = F.cross_entropy(z[6], graphic[1][idx])
                else:
                    idx = torch.randint(0, len(language[0][0]), (32,)); z = model(language[0][0][idx]); loss = F.cross_entropy(z[5], language[0][1][3][idx])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); ev = evaluate(model, (digits, operators, language, graphic))
        row = {"seed": seed, "params": model.count()}
        row.update({k: ev[k]["holdout"] for k in ("digit", "operators", "grapheme", "initial", "final", "tone", "graphic")})
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "atom_l1_unified_student_v8_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    keys = ["digit", "operators", "grapheme", "initial", "final", "tone", "graphic"]
    thr = {"digit": .90, "operators": .90, "grapheme": .85, "initial": .85, "final": .85, "tone": .85, "graphic": .90}
    res["passed"] = bool(all(min(r[k] for r in res["runs"]) >= thr[k] for k in keys))
    res["params"] = res["runs"][0]["params"]
    res["mean"] = {k: round(float(np.mean([r[k] for r in res["runs"]])), 4) for k in keys}
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("L1 unified shared-CNN student v8, 600 epochs, graphic 400/class, v7 schedule; standalone L1 student, "
                   "not unified-field backbone, not full L1; exam not used for training; no release.")
    open(os.path.join(HERE, "atom_l1_unified_student_v8_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
