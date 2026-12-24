# -*- coding: utf-8 -*-
"""l1_mask_task.py: L1-b last-content-token recovery from field (v13 real multimodal/text).
A = L1FieldCandidate with FieldTokenReader; B = same Transformer without field reader;
C = A with field disabled. Smoke/full; NOT a formal L1 gate; CPU only (DML field-reader
autograd assert unresolved). Pre-registration: L1-6.8M-掩码读出预注册-v1-20261222.md.
"""
import argparse, json, os, time, random
import torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D13 = os.path.join(ROOT, "教材", "扩展", "v13")
TAG = {"image": 256, "music": 257, "video": 258, "text": 259}
EOS = 260
DEV = "cpu"


def load(mod):
    return json.load(open(os.path.join(D13, mod + "_cards.json"), encoding="utf-8")).get("cards", [])


def seqs(mod):
    cards = load(mod)
    man = json.load(open(os.path.join(HERE, "l1_split_manifest.json"), encoding="utf-8"))
    if mod == "text":
        tr = [c for c in cards if c.get("split") == "train"]
        dv = [c for c in cards if c.get("split") == "dev"]
    else:
        dev_ids = set(man["modalities"][mod]["dev_card_ids"])
        tr = [c for c in cards if c.get("id") not in dev_ids]
        dv = [c for c in cards if c.get("id") in dev_ids]
    def s(c):
        toks = list(c.get("text", "").encode("utf-8")) if mod == "text" else [int(t) for t in c.get("tokens", [])]
        return [TAG[mod]] + toks + [EOS]
    return [s(c) for c in tr], [s(c) for c in dv]


def make_batch(orig_seqs, g, corrupt=True):
    xs, fs, ys = [], [], []
    for s in orig_seqs:
        s = list(s); pos = len(s) - 2; target = s[pos]
        if corrupt:
            cand = random.randrange(0, V)
            while cand == target: cand = random.randrange(0, V)
            s[pos] = cand
        xs.append(s); fs.append(s if not corrupt else (fs.append if False else None))
        ys.append(target)
    # field = original sequences (for smoke we regenerate properly below)
    return None


def make_examples(orig_seqs, g):
    xs, fs, ys = [], [], []
    for s in orig_seqs:
        f = list(s); pos = len(f) - 2; target = f[pos]
        x = list(s); cand = int(torch.randint(0, V, (1,), generator=g).item())
        while cand == target: cand = int(torch.randint(0, V, (1,), generator=g).item())
        x[pos] = cand
        xs.append(x); fs.append(f); ys.append(target)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def evaluate(m, orig_seqs, seed, use_field):
    g = torch.Generator().manual_seed(seed + 777)
    xs, fs, ys = make_examples(orig_seqs, g)
    m.eval(); ok = 0; total = 0; loss_sum = 0.0
    with torch.no_grad():
        for i in range(0, len(xs), 8):
            x = xs[i:i+8]; f = fs[i:i+8] if use_field else None; y = ys[i:i+8]
            lg = m(x, f)[:, -1, :]
            loss_sum += float(F.cross_entropy(lg, y)) * len(y)
            ok += int((lg.argmax(-1) == y).sum()); total += len(y)
    return {"acc": round(ok / max(total, 1), 4), "ce": round(loss_sum / max(total, 1), 4), "n": total}


def train_one(seed, epochs, max_train, out):
    random.seed(seed); torch.manual_seed(seed)
    data = {}
    for mod in ("image", "music", "video", "text"):
        tr, dv = seqs(mod)
        data[mod] = (tr[:max_train] if max_train else tr, dv)
    cand = L1FieldCandidate()
    base = L1FieldCandidate(); base.field_reader = None
    params = {"candidate": sum(p.numel() for p in cand.parameters()),
              "baseline_no_reader": sum(p.numel() for p in base.parameters())}
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4)
    opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    g = torch.Generator().manual_seed(seed + 11)
    steps = 0; t0 = time.time()
    for ep in range(epochs):
        cand.train(); base.train()
        for mod, (tr, dv) in data.items():
            if not tr: continue
            for i in range(0, len(tr), 8):
                x, f, y = make_examples(tr[i:i+8], g)
                lg = cand(x, f)[:, -1, :]
                loss = F.cross_entropy(lg, y)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
                lb = base(x, None)[:, -1, :]
                loss_b = F.cross_entropy(lb, y)
                opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
                steps += 1
    out["runs"].append({"seed": seed, "steps": steps, "elapsed_s": round(time.time() - t0, 2), "params": params})
    ev = {}
    for mod, (tr, dv) in data.items():
        ev[mod] = {"candidate": evaluate(cand, dv, seed, True), "baseline_no_reader": evaluate(base, dv, seed, False),
                   "field_empty": evaluate(cand, dv, seed, False)}
        print(seed, mod, ev[mod], flush=True)
    out["runs"][-1]["eval"] = ev
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261251])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-train", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "l1_mask_smoke_results.json"))
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if args.full:
        args.seeds = args.seeds or [20261251, 20261252, 20261253]
        args.epochs = args.epochs or 20
        args.max_train = args.max_train or 0
    out = {"note": "L1-b mask/last-token field-read task; smoke/full pre-study; NOT formal L1; CPU only; no spent sets",
           "pre_registration": "L1-6.8M-掩码读出预注册-v1-20261222.md",
           "status": "full" if args.full else "smoke", "epochs": args.epochs, "max_train": args.max_train,
           "runs": []}
    for seed in args.seeds:
        train_one(seed, args.epochs, args.max_train, out)
    open(args.out, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
