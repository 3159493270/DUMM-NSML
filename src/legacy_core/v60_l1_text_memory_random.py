# -*- coding: utf-8 -*-
"""E5c：L1 真实文本记忆任务（随机位置子串，必须定位）。"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from l1_char_lm import L1CharGPT

OUT = os.path.join(HERE, "v60_e5c_results.json")
MEM, QUERY = 75, 76


def load_arr():
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))].replace("\r\n", "\n")
    chars = sorted(set(body)); stoi = {c: i for i, c in enumerate(chars)}
    return [stoi.get(c, 0) for c in body]


def make_ep(arr, s, variant, gen):
    mem = arr[s:s + 64]
    p = int(torch.randint(0, 48, (1,), generator=gen))
    q = mem[p:p + 16]; y = mem[p + 16]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - 64), (1,), generator=gen)); mem = arr[s2:s2 + 64]
    ids = ([QUERY] + q) if variant == "no_memory" else ([MEM] + mem + [QUERY] + q)
    return ids, y


def run(variant, seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    train_starts = list(range(0, split - 64, 8)); val_starts = list(range(split, len(arr) - 64, 64))
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception:
        device = torch.device("cpu")
    m = L1CharGPT().to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-4); g = torch.Generator().manual_seed(seed + 1)
    for step in range(500):
        xs, ys = [], []
        for _ in range(16):
            s = train_starts[int(torch.randint(0, len(train_starts), (1,), generator=g))]
            a, y = make_ep(arr, s, variant, g); xs.append(a); ys.append(y)
        L = max(len(a) for a in xs); X = torch.full((len(xs), L), 0, dtype=torch.long)
        for i, a in enumerate(xs): X[i, :len(a)] = torch.tensor(a)
        logits = m(X.to(device))[torch.arange(len(X)), torch.tensor([L - 1] * len(X))]
        loss = F.cross_entropy(logits, torch.tensor(ys).to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = val_starts[int(torch.randint(0, len(val_starts), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg)
            X = torch.tensor([a]).to(device); pred = m(X)[0, len(a) - 1, :].argmax(-1)
            ok += int(int(pred) == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5c L1 real-text random-offset memory task; not full E3/AGI", "runs": {}}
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
