# -*- coding: utf-8 -*-
"""l1_fieldonly_readertrain.py: control v2 — backbone/head frozen; ONLY NSML
field_reader + fast_gate trained; course still only in the field. Uses cached
frozen hidden states for speed. Test spent v4 (diagnostic; NOT Gate2c/T2/T3).
"""
import json, os, re, time, torch
import torch.nn.functional as F
from gate2c_v4_eval import FieldSlotFastL1, build_slots, stack_slots, toks, eval_rows
from l1_fieldonly_course import load_chunks, jac

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "l1_bare_base_weights.pt")


def norm(s): return re.sub(r"\s+", "", s).lower()
def bgs(s):
    s = norm(s); return {s[i:i+2] for i in range(len(s)-1)} if len(s) >= 2 else {s}


def top_chunk(q, chunks):
    bq = bgs(q); best = -1.0; bi = 0
    for i, ch in enumerate(chunks):
        bt = bgs(ch.decode("utf-8", "ignore"))
        sc = len(bq & bt) / max(1, len(bq | bt))
        if sc > best: best = sc; bi = i
    return bi


def main():
    torch.manual_seed(20261331)
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    v4 = json.load(open(os.path.join(HERE, "new_holdout_v4_deepseek_frozen.json"), encoding="utf-8"))["items"]
    train = man["train_queries"]
    dict_chunks, prose_chunks = load_chunks()
    print("chunks", len(dict_chunks), len(prose_chunks), flush=True)
    model = FieldSlotFastL1()
    model.load_state_dict(torch.load(BASE, map_location="cpu")["state_dict"])
    slots = build_slots(kb); ids, mask = stack_slots(slots)
    model._slot_ids = ids; model._slot_mask = mask
    for p in model.parameters(): p.requires_grad = False
    for p in model.field_reader.parameters(): p.requires_grad = True
    model.fast_gate.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("trainable", sum(p.numel() for p in trainable), "total", sum(p.numel() for p in model.parameters()), flush=True)
    s = model.slot_summaries().detach()  # [42,D]
    q0_emb = model.embed
    def prep(q):
        x = torch.tensor([toks(q)], dtype=torch.long)
        h = model.encoder(model.embed(x) + model.pos(torch.arange(x.size(1)).unsqueeze(0)))
        last = h[:, -1, :].detach()
        q0 = model.embed(x[:, 0]).detach()
        di = top_chunk(q, dict_chunks); pi = top_chunk(q, prose_chunks)
        fe = torch.cat([s, model.embed(torch.tensor(list(dict_chunks[di]) + list(prose_chunks[pi]), dtype=torch.long))], dim=0).detach()
        return last, q0, fe, di, pi
    t0 = time.time()
    tr = []
    for it in train:
        last, q0, fe, _, _ = prep(it["prompt"]); tr.append((last, q0, fe, sid[it["slot"]]))
    print("prep_train", len(tr), "sec", round(time.time()-t0, 1), flush=True)
    W = torch.einsum('nd,ne->de', s, s) / s.size(0)
    opt = torch.optim.Adam(trainable, lr=5e-4); steps = 800
    for step in range(steps):
        idx = [int(torch.randint(0, len(tr), (1,)).item()) for _ in range(16)]
        lasts = torch.stack([tr[i][0][0] for i in idx], 0)  # [16,D]
        q0s = torch.stack([tr[i][1][0] for i in idx], 0)
        fes = torch.stack([tr[i][2] for i in idx], 0)
        ys = torch.tensor([tr[i][3] for i in idx], dtype=torch.long)
        fast = torch.einsum('de,be->bd', W, q0s)
        last = lasts + torch.sigmoid(model.fast_gate) * fast + model.field_reader(lasts, fes)
        logits = model.head(model.ln(last))[:, :42]
        loss = F.cross_entropy(logits, ys)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step()
        if step % 200 == 0 or step == steps-1: print("RD", step, round(float(loss.detach()), 4), flush=True)
    model.eval()
    # eval v4 arms
    arms = {"empty": [], "dict": [], "prose": [], "dict+prose": [], "corrupt": []}
    qprep = []
    for it in v4:
        last, q0, fe, di, pi = prep(it["q"]); qprep.append((last, q0, fe, di, pi))
    for i, it in enumerate(v4):
        last, q0, fe, di, pi = qprep[i]
        arms["empty"].append((last, q0, s))
        arms["dict"].append((last, q0, torch.cat([s, model.embed(torch.tensor(list(dict_chunks[di])))])))
        arms["prose"].append((last, q0, torch.cat([s, model.embed(torch.tensor(list(prose_chunks[pi])))])))
        arms["dict+prose"].append((last, q0, fe))
        j = (i + 7) % len(v4); _, _, _, dj, pj = qprep[j]
        arms["corrupt"].append((last, q0, torch.cat([s, model.embed(torch.tensor(list(dict_chunks[dj]) + list(prose_chunks[pj])))])))
    bpred = [max(range(len(kb)), key=lambda i: (jac(it["q"], kb[i]["q"]), -i)) for it in v4]
    B = eval_rows(v4, kb, sid, bpred)
    out = {"note": "Field-only control v2: backbone/head frozen; only NSML field_reader+fast_gate trained; course only in field; test spent v4; NOT Gate2c/T2/T3",
           "trainable_params": sum(p.numel() for p in trainable), "total_params": sum(p.numel() for p in model.parameters()),
           "steps": steps, "elapsed_s": round(time.time()-t0, 1), "B": {"must": B["must"], "slot": B["slot"]}, "arms": {}}
    for arm, rows in arms.items():
        pred = []
        with torch.no_grad():
            for last, q0, fe in rows:
                fast = torch.einsum('de,be->bd', W, q0)
                l = last + torch.sigmoid(model.fast_gate) * fast + model.field_reader(last, fe.unsqueeze(0))
                pred.append(int(model.head(model.ln(l))[:, :42].argmax(-1)))
        R = eval_rows(v4, kb, sid, pred)
        out["arms"][arm] = {"must": R["must"], "slot": R["slot"], "exact": R["exact"]}
        print("ARM", arm, R["must"], R["slot"], flush=True)
    open(os.path.join(HERE, "l1_fieldonly_readertrain_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("DONE", json.dumps({"B": out["B"], "arms": out["arms"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
