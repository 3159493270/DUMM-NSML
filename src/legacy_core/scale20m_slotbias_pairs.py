# -*- coding: utf-8 -*-
"""Slot-bias all-pairs overwrite diagnostic: duplicate key at any (a,b) a<b, new value at b;
train only 4 slot_bias params 100 steps; eval heldout overwrite/new/old + normal.
Diagnostic only; not full T2/20M completion/factory."""
import json, os, time, torch
import torch.nn as nn
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_slotbias_pairs_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix11.pt")
SEED = 20263401
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def make_overwrite(cards, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        a, b = PAIRS[i % len(PAIRS)]
        wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
        ka = int(ep["key_targets"][a]); oldv = int(ep["value_targets"][a]); newv = (oldv + 1) % 16
        ids[wp[b] - 2] = ka; ids[wp[b]] = tr.MEMORY_LO + newv
        ep["key_targets"][b] = ka; ep["value_targets"][b] = newv
        qpos = ep["mem_query_pos"]; ids[qpos] = ka; tgt[qpos] = tr.MEMORY_LO + newv
        out.append((ep, oldv, newv))
    return out


def normal_eps(cards, base, n):
    return [tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            for i in range(n)]


def move(ep, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}


def eval_ow(model, eps, dev):
    new = old = other = 0; kw = 0.0
    with torch.no_grad():
        for ep, oldv, newv in eps:
            e = move(ep, dev); o = qf.run_qfix(model, e, "full")
            p = int(o["mem_logits"].argmax(-1))
            if p == tr.MEMORY_LO + newv: new += 1
            elif p == tr.MEMORY_LO + oldv: old += 1
            else: other += 1
            kw += float(o["key_acc"])
    n = len(eps)
    return {"new_acc": round(new / n, 4), "old_acc": round(old / n, 4),
            "other_acc": round(other / n, 4), "key_acc": round(kw / n, 4)}


def eval_normal(model, eps, dev):
    mem = cls = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            e = move(ep, dev); o = qf.run_qfix(model, e, "full"); q = e["mem_query_pos"]
            mem += int(o["mem_logits"].argmax(-1) == e["target_ids"][q])
            cls += int(o["class_logits"].argmax(-1) == e["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    n = len(eps)
    return {"mem_acc": round(mem / n, 4), "class_acc": round(cls / n, 4),
            "key_acc": round(kw / n, 4), "value_acc": round(vw / n, 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model.register_parameter("slot_bias", nn.Parameter(torch.zeros(4, device=dev)))
    model = model.to(dev); model.eval()
    for n, p in model.named_parameters():
        p.requires_grad_(n == "slot_bias")
    train_ow = make_overwrite(cards, 11000, 64)
    eval_ow = make_overwrite(cards, 12000, 64)
    norm = normal_eps(cards, 8000, 64)
    before = {"overwrite": eval_ow_eval(model, eval_ow, dev), "normal": eval_normal(model, norm, dev),
              "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()]}
    opt = torch.optim.Adam([model.slot_bias], lr=0.05)
    losses = []; t0 = time.time()
    for step in range(1, 101):
        ep, oldv, newv = train_ow[(step - 1) % len(train_ow)]
        e = move(ep, dev)
        o = qf.run_qfix(model, e, "full")
        loss = o["mem_loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 50, 100):
            print("STEP", step, "loss", round(losses[-1], 4),
                  "bias", [round(float(x), 3) for x in model.slot_bias.detach().cpu()], flush=True)
    after = {"overwrite": eval_ow_eval(model, eval_ow, dev), "normal": eval_normal(model, norm, dev),
             "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()]}
    res = {"note": "Diagnostic only: all-pair overwrite slot_bias (4 params), qfix11 frozen, 100 steps; NOT full T2/20M completion/factory; no release",
           "before": before, "after": after, "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "elapsed_s": round(time.time() - t0, 1), "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


def eval_ow_eval(model, eps, dev):
    return eval_ow(model, eps, dev)


if __name__ == "__main__":
    main()
