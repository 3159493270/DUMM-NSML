# -*- coding: utf-8 -*-
"""native_r2j_label_head_3seed.py: R2j — 3-seed label readout head on frozen NativeFieldDyn
+ dynamic-neuron on/off control; no backbone update, no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2i_label_head as I

OUT = os.path.join(HERE, "native_r2j_label_head_3seed_results.json")
BASE = os.path.join(HERE, "ckpt_r2f_replay", "seed20261221_trained.pt")
SEEDS = [20261221, 20261222, 20261223]


def hidden(m, prompt, dyn_on=True):
    with torch.no_grad():
        h, _ = m.gru(m.embed(torch.tensor(prompt, dtype=torch.long))[None])
        h = h[0]
        if dyn_on:
            act = F.relu(h @ m.dyn_in.t()) * m.dyn_active.float()
            h = h + (act @ m.dyn_out.t())
        return h[-1].detach()


def eval_head(m, mod, head, labels, dev, dyn_on=True):
    ex = 0; n = len(dev)
    with torch.no_grad():
        for p, want, _ in dev:
            lg = head(hidden(m, p, dyn_on)[None]); got = labels[int(lg.argmax(-1))]
            if got == want: ex += 1
    return round(ex / max(1, n), 4)


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(BASE); m.eval()
    data = {mod: (I.load(m, "train", mod), I.load(m, "dev", mod)) for mod in ("music", "video", "image")}
    res = {"note": "R2j label readout head, 3 seeds, frozen NativeFieldDyn; full vs dynoff; not generative; no comment writes",
           "checkpoint": BASE, "active_neurons": int(m.dyn_active.sum()), "seeds": SEEDS, "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        run = {"seed": seed, "head": {}}
        for mod, (tr, dv) in data.items():
            labels = sorted(set(l for _, l, _ in tr)); lid = {l: i for i, l in enumerate(labels)}
            X = torch.stack([hidden(m, p) for p, _, _ in tr]); Y = torch.tensor([lid[l] for _, l, _ in tr])
            head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
            for step in range(300):
                loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
            full = eval_head(m, mod, head, labels, dv, True)
            dynoff = eval_head(m, mod, head, labels, dv, False)
            # train head again on dynoff hidden as proper dynoff control
            Xo = torch.stack([hidden(m, p, False) for p, _, _ in tr])
            ho = nn.Linear(N.D, len(labels)); oo = torch.optim.Adam(ho.parameters(), lr=1e-2)
            for step in range(300):
                lo = F.cross_entropy(ho(Xo), Y); oo.zero_grad(); lo.backward(); oo.step()
            dynoff_train = eval_head(m, mod, ho, labels, dv, False)
            run["head"][mod] = {"train_acc": round(float((head(X).argmax(-1) == Y).float().mean()), 4),
                                "full_exact": full, "dynoff_samehead_exact": dynoff,
                                "dynoff_trained_exact": dynoff_train,
                                "unseen_dev": sum(1 for _, w, _ in dv if w not in lid)}
        run["mean_full"] = round(sum(run["head"][k]["full_exact"] for k in ("music", "video", "image")) / 3, 4)
        run["mean_dynoff_trained"] = round(sum(run["head"][k]["dynoff_trained_exact"] for k in ("music", "video", "image")) / 3, 4)
        res["runs"].append(run)
        print("seed", seed, {k: (v["full_exact"], v["dynoff_trained_exact"]) for k, v in run["head"].items()},
              "mean", run["mean_full"], run["mean_dynoff_trained"], flush=True)
    res["text_dev_ce"] = R2.text_ce(m, True, True)
    for mod in ("music", "video", "image"):
        vals = [r["head"][mod]["full_exact"] for r in res["runs"]]
        res.setdefault("summary", {})[mod] = {"mean_full": round(sum(vals) / len(vals), 4),
                                              "std_full": round((sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals)) ** 0.5, 4)}
    vals = [r["mean_full"] for r in res["runs"]]
    res["summary"]["mean_full"] = round(sum(vals) / len(vals), 4)
    res["summary"]["std_mean_full"] = round((sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals)) ** 0.5, 4)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"summary": res["summary"], "text_dev_ce": res["text_dev_ce"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
