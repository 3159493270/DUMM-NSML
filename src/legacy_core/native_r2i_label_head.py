# -*- coding: utf-8 -*-
"""native_r2i_label_head.py: R2i multimodal label readout adapter (per-modality linear head on
frozen NativeFieldDyn hidden state) — tests whether label identity is linearly present;
not generative exact, not a full retrain; no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2i_label_head_results.json")
BASE = os.path.join(HERE, "ckpt_r2f_replay", "seed20261221_trained.pt")
CHUNK, SEED = 64, 20261221


def prompt_for(card, tag):
    toks = [int(t) & 255 for t in card.get("tokens", [])]
    # keep prompt <= 64: tag + tail tokens + EOS + TAG_TEXT
    toks = toks[-(CHUNK - 4):]
    return [tag] + toks + [N.EOS, N.TAG_TEXT]


def hidden(m, prompt):
    with torch.no_grad():
        h, _ = m.gru(m.embed(torch.tensor(prompt, dtype=torch.long))[None])
        h = h[0]
        act = F.relu(h @ m.dyn_in.t()) * m.dyn_active.float()
        h2 = h + (act @ m.dyn_out.t())
        return h2[-1].detach()


def load(m, split, mod):
    tag, fn = N.MOD[mod]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    out = []
    for c in cards:
        if c.get("split") != split: continue
        out.append((prompt_for(c, tag), str(c.get("title", "")), c))
    return out


def train_head(m, mod, train_items, dev_items):
    labels = sorted(set(l for _, l, _ in train_items))
    lid = {l: i for i, l in enumerate(labels)}
    X = torch.stack([hidden(m, p) for p, _, _ in train_items]); Y = torch.tensor([lid[l] for _, l, _ in train_items])
    head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for step in range(300):
        logits = head(X); loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        logits = head(X); loss = float(F.cross_entropy(logits, Y)); acc = float((logits.argmax(-1) == Y).float().mean())
    ex = 0; unseen = 0; samples = []
    with torch.no_grad():
        for p, want, _ in dev_items:
            lg = head(hidden(m, p)[None]); got = labels[int(lg.argmax(-1))]
            if got == want: ex += 1
            if want not in lid: unseen += 1
            if len(samples) < 3: samples.append({"want": want, "got": got})
    return {"train_n": len(train_items), "dev_n": len(dev_items), "classes": len(labels),
            "train_acc": round(acc, 4), "train_ce": round(loss, 4),
            "dev_exact": round(ex / max(1, len(dev_items)), 4),
            "dev_unseen_labels": unseen, "samples": samples}


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE); m.eval()
    res = {"note": "R2i label readout adapter: per-modality linear head on frozen NativeFieldDyn hidden state; not generative; no comments posted",
           "checkpoint": BASE, "active_neurons": int(m.dyn_active.sum()), "head": {}}
    for mod in ("music", "video", "image"):
        tr = load(m, "train", mod); dv = load(m, "dev", mod)
        r = train_head(m, mod, tr, dv); res["head"][mod] = r
        print(mod, r, flush=True)
    res["mean_dev_exact"] = round(sum(res["head"][k]["dev_exact"] for k in ("music", "video", "image")) / 3, 4)
    res["text_dev_ce"] = R2.text_ce(m, True, True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
