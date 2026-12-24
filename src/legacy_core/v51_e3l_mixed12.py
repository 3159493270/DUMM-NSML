# -*- coding: utf-8 -*-
"""E3l：文本+图像+12带音频+memory token 的混合 9 类任务，shared vs adapter。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v44_e3d_modality_adapter import AdapterGPT
from v34_mm_memory_class import load
from v50_e3k_audio12 import protos as audio_protos

OUT = os.path.join(HERE, "v51_e3l_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LB = 240
TEXT, IMG, AUD = 1, 2, 3


def get_protos():
    tr = load("train"); imgs = []
    by = {}
    for ids, typ, lab in tr["image"]: by.setdefault(lab, ids)
    imgs = [by[l] for l in sorted(by)][:3]
    auds = audio_protos()[:3]  # 12-token 12-band audio, ids 128..175
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))]
    chars = sorted(set(body)); picks = [chars[0], chars[10], chars[20]]
    texts = [[224 + i] * 8 for i in range(3)]  # 3 个真实字符，文本 token 区 224..226
    return [(texts[i], TEXT) for i in range(3)] + [(imgs[i], IMG) for i in range(3)] + [(auds[i], AUD) for i in range(3)]


def make_ep(P, gen, variant):
    C = len(P); mapping = torch.randperm(C, generator=gen).tolist(); c = int(torch.randint(0, C, (1,), generator=gen))
    if variant == "no_memory":
        ids = [QUERY] + list(P[c][0]); ty = [MQ] * (1 + len(P[c][0]))
        return ids, ty, LB + mapping[c]
    ids = [WRITE]; ty = [MW]
    vals = torch.randperm(C, generator=gen).tolist() if variant == "corrupt" else mapping
    for j, (p, pt) in enumerate(P):
        ids += list(p); ty += [MK] * len(p); ids.append(LB + vals[j]); ty.append(MV)
    ids += [QUERY] + list(P[c][0]); ty += [MQ] + [MQ] * len(P[c][0])
    return ids, ty, LB + mapping[c]


def batch(P, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_ep(P, gen, variant); xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def run(model_cls, seed, variant):
    torch.manual_seed(seed); P = get_protos(); m = model_cls(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, pos = batch(P, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, variant); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        return float((pred == Y).float().mean())


def main():
    res = {"note": "E3l text+image+audio12-mixed 9 classes; shared vs adapter; not full E3/AGI", "runs": {}}
    for name, cls, variant in (("shared_full", UnifiedTokenGPT, "full"), ("shared_no_memory", UnifiedTokenGPT, "no_memory"),
                               ("shared_corrupt", UnifiedTokenGPT, "corrupt"), ("adapter_full", AdapterGPT, "full")):
        accs = [round(run(cls, s, variant), 3) for s in (0, 1, 2)]
        res["runs"][name] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(name, res["runs"][name], flush=True)
    sf = res["runs"]["shared_full"]["mean"]; nm = res["runs"]["shared_no_memory"]["mean"]
    co = res["runs"]["shared_corrupt"]["mean"]; ad = res["runs"]["adapter_full"]["mean"]
    res["passed_prereg"] = bool(sf >= 0.75 and nm <= 0.35 and co <= 0.45 and sf >= ad - 0.05)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
