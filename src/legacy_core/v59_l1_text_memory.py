# -*- coding: utf-8 -*-
"""E5b：L1 真实文本 memory-token 任务（DirectML；book_analects）。"""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from l1_char_lm import L1CharGPT, V

OUT = os.path.join(HERE, "v59_e5b_results.json")
MEM, QUERY = 75, 76


def load_arr():
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))].replace("\r\n", "\n")
    chars = sorted(set(body)); stoi = {c: i for i, c in enumerate(chars)}
    return [stoi.get(c, 0) for c in body], len(chars)


def make_ep(arr, start, variant, gen):
    mem = arr[start:start + 64]; q = arr[start:start + 32]; y = arr[start + 32]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - 64), (1,), generator=gen))
        mem = arr[s2:s2 + 64]
    if variant == "no_memory":
        ids = [QUERY] + q
    else:
        ids = [MEM] + mem + [QUERY] + q
    return ids, y


def make_batch(arr, starts, n, variant, gen):
    xs, ys = [], []
    for _ in range(n):
        s = int(starts[int(torch.randint(0, len(starts), (1,), generator=gen))])
        a, y = make_ep(arr, s, variant, gen); xs.append(a); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 0, dtype=torch.long)
    for i, a in enumerate(xs): X[i, :len(a)] = torch.tensor(a)
    return X, torch.tensor(ys)


def run(variant, seed):
    torch.manual_seed(seed); arr, nchar = load_arr()
    split = int(len(arr) * 0.8)
    train_starts = [(i, i) for i in range(0, split - 64, 8)]
    val_starts = [(i, i) for i in range(split, len(arr) - 64, 8)]
    starts = [s for s, _ in train_starts]
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception:
        device = torch.device("cpu")
    m = L1CharGPT().to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-4); g = torch.Generator().manual_seed(seed + 1)
    for step in range(500):
        X, Y = make_batch(arr, starts, 16, variant, g)
        logits = m(X.to(device))[torch.arange(len(X)), torch.tensor([X.shape[1] - 1] * len(X))]
        loss = F.cross_entropy(logits, Y.to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); val_starts = [s for s in range(split, len(arr) - 64, 64)]
    ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            X, Y = make_batch(arr, val_starts, 1, variant, tg)
            pred = m(X.to(device))[0, X.shape[1] - 1, :].argmax(-1)
            ok += int(int(pred) == int(Y[0])); n += 1
    return ok / max(1, n)


def main():
    res = {"note": "E5b L1 real-text memory-token task book_analects; not full E3/AGI", "runs": {}}
    t0 = time.perf_counter()
    for variant in ("full", "no_memory", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; nm = res["runs"]["no_memory"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.70 and f - nm >= 0.20 and c <= 0.30)
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
