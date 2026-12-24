# -*- coding: utf-8 -*-
"""native_r0j_3seed.py: 3-seed replication of integrated b100 recipe (R0c field recall ->
R0d 80 replay -> R0f 100 segmented bits) from r200; audit field/cat/sun/text + multimodal readout."""
import json, os, sys, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2
import native_r0c_field_backbone as C
import native_r0e_integration_audit as A
import native_r2i_label_head as I
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0j_3seed_results.json")
CKPT_DIR = os.path.join(HERE, "ckpt_r0j_3seed")
R200 = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")
SEEDS = [20261221, 20261222, 20261223]


def text_stream():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    s = []
    for c in cards:
        if c.get("split") != "train": continue
        s += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    return s


def recall_acc(m):
    with torch.no_grad():
        full = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        off = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
    return round(full, 4), round(off, 4)


def multi_readout(m, seed):
    torch.manual_seed(seed); random.seed(seed)
    data = {mod: (I.load(m, "train", mod), I.load(m, "dev", mod)) for mod in ("music", "video", "image")}
    out = {}
    for mod, (tr, dv) in data.items():
        labels = sorted(set(l for _, l, _ in tr)); lid = {l: i for i, l in enumerate(labels)}
        X = torch.stack([J.hidden(m, p) for p, _, _ in tr]); Y = torch.tensor([lid[l] for _, l, _ in tr])
        head = nn.Linear(N.D, len(labels)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        for _ in range(300):
            loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
        ex = 0
        with torch.no_grad():
            for p, want, _ in dv:
                got = labels[int(head(J.hidden(m, p)[None]).argmax(-1))]
                if got == want: ex += 1
        out[mod] = round(ex / max(1, len(dv)), 4)
    out["mean"] = round(sum(out[k] for k in ("music", "video", "image")) / 3, 4)
    return out


def main():
    text = torch.tensor(text_stream(), dtype=torch.long)
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220); items = c_items + s_items
    res = {"note": "R0j 3-seed integrated b100 recipe from same r200: field recall 600 + replay 80 + bit 100; audit field/cat/sun/text/multi; no comments posted",
           "base_checkpoint": R200, "seeds": SEEDS, "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed); t0 = time.time()
        m, _ = T.load_dyn(R200); m.train()
        opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; rng = random.Random(seed)
        for step in range(1, 601):
            v = rng.choice(C.VALS); y = torch.tensor([C.VALS.index(v)])
            loss = F.cross_entropy(C.logits_full(m, v)[None], y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        # replay 80
        m.field_ids = torch.zeros(0, dtype=torch.long); pos = 0; opt2 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        for step in range(1, 81):
            if pos + 64 > len(text): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
            ch = text[pos:pos + 64]; pos += 64
            lg, tg = m.train_chunk(ch); lo = F.cross_entropy(lg, tg)
            opt2.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt2.step()
            if m.param_version != seen: opt2 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        # bit 100
        opt3 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        for step in range(1, 101):
            m.field_ids = torch.zeros(0, dtype=torch.long)
            ch, plen, posv = items[(step - 1) % len(items)]
            lg, tg = m.train_chunk(torch.tensor(ch, dtype=torch.long))
            mask = torch.zeros_like(tg, dtype=torch.bool); mask[plen - 1:] = True
            lo = F.cross_entropy(lg[mask][:, :2], tg[mask])
            opt3.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt3.step()
            if m.param_version != seen: opt3 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        m.eval()
        cat, sun = A.seg_eval(m, cp, sp, cb, sb, c_items, s_items)
        ffull, foff = recall_acc(m); tce = R2.text_ce(m, True, True)
        mm = multi_readout(m, seed)
        r = {"seed": seed, "field_full": ffull, "field_memoff": foff, "cat": cat, "sun": sun,
             "text_dev_ce": tce, "multimodal_readout": mm, "active_neurons": int(m.dyn_active.sum()),
             "elapsed_s": round(time.time() - t0, 1)}
        res["runs"].append(r)
        os.makedirs(CKPT_DIR, exist_ok=True)
        torch.save({"seed": seed, "model": m.state_dict()}, os.path.join(CKPT_DIR, "seed%d.pt" % seed))
        print("seed", seed, "field", ffull, "cat", cat["bit_acc"], "sun", sun["bit_acc"], "text", tce, "mm", mm, flush=True)
    for k in ("field_full", "field_memoff"):
        vals = [r[k] for r in res["runs"]]
        res.setdefault("summary", {})[k] = {"mean": round(sum(vals) / len(vals), 4)}
    for k in ("cat", "sun"):
        vals = [r[k]["bit_acc"] for r in res["runs"]]
        res["summary"][k + "_bit_acc"] = {"mean": round(sum(vals) / len(vals), 4),
                                          "std": round((sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals)) ** 0.5, 4)}
    vals = [r["text_dev_ce"] for r in res["runs"]]
    res["summary"]["text_dev_ce"] = {"mean": round(sum(vals) / len(vals), 4),
                                     "std": round((sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals)) ** 0.5, 4)}
    vals = [r["multimodal_readout"]["mean"] for r in res["runs"]]
    res["summary"]["multimodal_readout_mean"] = {"mean": round(sum(vals) / len(vals), 4),
                                                 "std": round((sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals)) ** 0.5, 4)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"summary": res["summary"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
