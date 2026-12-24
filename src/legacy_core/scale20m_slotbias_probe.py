# -*- coding: utf-8 -*-
"""Learned 4-slot bias for overwrite tie-break: load qfix11, add slot_bias (4 params),
freeze others, train on overwrite episodes, eval overwrite + normal heldout.
Diagnostic only; not full T2/20M completion/factory."""
import json, os, time, torch
import torch.nn as nn
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_slotbias_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix11.pt")
SEED = 20263401


def overwrite_eps(cards, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
        k0 = int(ep["key_targets"][0]); oldv = int(ep["value_targets"][0]); newv = (oldv + 1) % 16
        ids[wp[1] - 2] = k0; ids[wp[1]] = tr.MEMORY_LO + newv
        ep["key_targets"][1] = k0; ep["value_targets"][1] = newv
        qpos = ep["mem_query_pos"]; ids[qpos] = k0; tgt[qpos] = tr.MEMORY_LO + newv
        out.append((ep, oldv, newv))
    return out


def normal_eps(cards, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        out.append(ep)
    return out


def move(ep, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}


def eval_overwrite(model, eps, dev):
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
    mem_ok = cls_ok = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            e = move(ep, dev); o = qf.run_qfix(model, e, "full"); q = e["mem_query_pos"]
            mem_ok += int(o["mem_logits"].argmax(-1) == e["target_ids"][q])
            cls_ok += int(o["class_logits"].argmax(-1) == e["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    n = len(eps)
    return {"mem_acc": round(mem_ok / n, 4), "class_acc": round(cls_ok / n, 4),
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
    ow = overwrite_eps(cards, 10000, 64)
    norm = normal_eps(cards, 8000, 64)
    before = {"overwrite": eval_overwrite(model, ow, dev), "normal": eval_normal(model, norm, dev),
              "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()]}
    opt = torch.optim.Adam([model.slot_bias], lr=0.05)
    losses = []; t0 = time.time()
    for step in range(1, 101):
        ep, oldv, newv = ow[(step - 1) % len(ow)]
        e = move(ep, dev)
        o = qf.run_qfix(model, e, "full")
        loss = o["mem_loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 50, 100):
            print("STEP", step, "loss", round(losses[-1], 4),
                  "bias", [round(float(x), 3) for x in model.slot_bias.detach().cpu()], flush=True)
    after = {"overwrite": eval_overwrite(model, ow, dev), "normal": eval_normal(model, norm, dev),
             "slot_bias": [round(float(x), 4) for x in model.slot_bias.detach().cpu()]}
    res = {"note": "Diagnostic only: learned 4-slot bias for overwrite tie-break, qfix11 frozen otherwise, 100 steps; NOT full T2/20M completion/factory; no release",
           "before": before, "after": after, "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "elapsed_s": round(time.time() - t0, 1), "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
