# -*- coding: utf-8 -*-
"""l1_fieldonly_reader.py: control v2 — frozen backbone; only train the NSML
field reader (field_reader + fast_gate); course still only in the field.
Base core weights frozen; course never written to weights. Test spent v4 diagnostic.
"""
import json, os, re, time, torch
import torch.nn.functional as F
from gate2c_v4_eval import FieldSlotFastL1, build_slots, stack_slots, toks, eval_rows
from l1_fieldonly_course import load_chunks, jac, forward_extra

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "l1_bare_base_weights.pt")
CHUNK = 512


def top_chunk(q, chunks):
    bq = set()
    s = re.sub(r"\s+", "", q).lower()
    bq = {s[i:i+2] for i in range(len(s)-1)}
    best = -1.0; bi = 0
    for i, ch in enumerate(chunks):
        t = re.sub(r"\s+", "", ch.decode("utf-8", "ignore")).lower()
        bt = {t[j:j+2] for j in range(len(t)-1)}
        sc = len(bq & bt) / max(1, len(bq | bt))
        if sc > best: best = sc; bi = i
    return bi


def main():
    torch.manual_seed(20261321)
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    v4 = json.load(open(os.path.join(HERE, "new_holdout_v4_deepseek_frozen.json"), encoding="utf-8"))["items"]
    train = man["train_queries"]
    dict_chunks, prose_chunks = load_chunks()
    print("chunks", len(dict_chunks), len(prose_chunks), flush=True)
    # precompute top chunks for train/v4
    ret = {}
    for it in train + v4:
        q = it.get("prompt") or it.get("q")
        ret[q] = (dict_chunks[top_chunk(q, dict_chunks)], prose_chunks[top_chunk(q, prose_chunks)])
    print("retrieval done", flush=True)
    model = FieldSlotFastL1()
    ck = torch.load(BASE, map_location="cpu")
    model.load_state_dict(ck["state_dict"])
    slots = build_slots(kb); sids, smask = stack_slots(slots)
    model._slot_ids = sids; model._slot_mask = smask
    # freeze everything except the NSML read head
    for p in model.parameters(): p.requires_grad = False
    for p in model.field_reader.parameters(): p.requires_grad = True
    model.fast_gate.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("trainable_params", sum(p.numel() for p in trainable), flush=True)
    opt = torch.optim.Adam(trainable, lr=5e-4)
    tx = [(it, toks(it["prompt"]), sid[it["slot"]]) for it in train]
    t0 = time.time(); steps = 2000
    for step in range(steps):
        batch = [tx[int(torch.randint(0, len(tx), (1,)).item())] for _ in range(16)]
        maxlen = max(len(x) for _, x, _ in batch)
        pad = torch.zeros((16, maxlen), dtype=torch.long); ys = []
        for j, (it, x, y) in enumerate(batch):
            pad[j, :len(x)] = torch.tensor(x, dtype=torch.long); ys.append(y)
        # use dict+prose course field; base core frozen
        exs = [ret[it["prompt"]][0] + ret[it["prompt"]][1] for it, _, _ in batch]
        # forward per sample (extra field differs per sample)
        logits = []
        for j in range(16):
            lg = forward_extra(model, pad[j:j+1], exs[j])[:, -1, :42]
            logits.append(lg)
        logits = torch.cat(logits, 0)
        loss = F.cross_entropy(logits, torch.tensor(ys, dtype=torch.long))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step()
        if step % 500 == 0 or step == steps-1: print("RD", step, round(float(loss.detach()), 4), flush=True)
    model.eval()
    # evaluate arms
    arms = {"empty": [], "dict": [], "prose": [], "dict+prose": [], "corrupt": []}
    for i, it in enumerate(v4):
        di = top_chunk(it["q"], dict_chunks); pi = top_chunk(it["q"], prose_chunks)
        arms["empty"].append(None); arms["dict"].append(dict_chunks[di]); arms["prose"].append(prose_chunks[pi])
        arms["dict+prose"].append(dict_chunks[di] + prose_chunks[pi])
        j = (i + 7) % len(v4); dj = top_chunk(v4[j]["q"], dict_chunks); pj = top_chunk(v4[j]["q"], prose_chunks)
        arms["corrupt"].append(dict_chunks[dj] + prose_chunks[pj])
    bpred = [max(range(len(kb)), key=lambda i: (jac(it["q"], kb[i]["q"]), -i)) for it in v4]
    B = eval_rows(v4, kb, sid, bpred)
    out = {"note": "Field-only control v2: backbone frozen; only NSML reader (field_reader+fast_gate) trained; course only in field; test spent v4; NOT Gate2c/T2/T3",
           "trainable_params": sum(p.numel() for p in trainable), "total_params": sum(p.numel() for p in model.parameters()),
           "steps": steps, "elapsed_s": round(time.time()-t0, 1), "B": {"must": B["must"], "slot": B["slot"]}, "arms": {}}
    for arm, extras in arms.items():
        pred = []
        with torch.no_grad():
            for it, ex in zip(v4, extras):
                x = torch.tensor([toks(it["q"])], dtype=torch.long)
                pred.append(int(forward_extra(model, x, ex)[:, -1, :42].argmax(-1)))
        R = eval_rows(v4, kb, sid, pred)
        out["arms"][arm] = {"must": R["must"], "slot": R["slot"], "exact": R["exact"], "items": R["items"]}
        print("ARM", arm, R["must"], R["slot"], R["exact"], flush=True)
    open(os.path.join(HERE, "l1_fieldonly_reader_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("DONE", json.dumps({"B": out["B"], "arms": {k: {"must": v["must"], "slot": v["slot"]} for k, v in out["arms"].items()}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
