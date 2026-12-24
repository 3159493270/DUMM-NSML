# -*- coding: utf-8 -*-
"""T4r2b: qfix12 slow-only replay 20 steps, lr=1e-5, mixed 3:1 normal/overwrite; eval both.
Eval mode; base/fast/pages should stay fixed; slow changes. Diagnostic only."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_t4r2b_results.json")
CKPT = os.path.join(HERE, "scale20m_qvec_slotbias_joint2.pt")
SAVE = os.path.join(HERE, "scale20m_t4r2b.pt")
SEED = 20263401
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def overwrite_eps(cards, base, n):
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
    new = old = other = 0
    with torch.no_grad():
        for ep, oldv, newv in eps:
            e = move(ep, dev); o = model.run(e, "full"); p = int(o["mem_logits"].argmax(-1))
            new += int(p == tr.MEMORY_LO + newv); old += int(p == tr.MEMORY_LO + oldv)
            other += int(p not in (tr.MEMORY_LO + newv, tr.MEMORY_LO + oldv))
    n = len(eps)
    return {"new_acc": round(new / n, 4), "old_acc": round(old / n, 4), "other_acc": round(other / n, 4)}


def eval_normal(model, eps, dev):
    mem = cls = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            e = move(ep, dev); o = model.run(e, "full"); q = e["mem_query_pos"]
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
    model = load_qvec(CKPT).to(dev); model.eval()
    ow_eval = overwrite_eps(cards, 10000, 64)
    norm_eval = normal_eps(cards, 8000, 64)
    before = {"overwrite": eval_ow(model, ow_eval, dev), "normal": eval_normal(model, norm_eval, dev)}
    count0 = int(model.nsml_count.item())
    base0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
             if not k.startswith("slow") and not k.startswith("fast") and k != "mem_field"}
    fast0 = model.fast.detach().cpu().clone(); slow0 = model.slow.detach().cpu().clone()
    pages0 = model.nsml_pages[:count0].detach().cpu().clone()
    for n, p in model.named_parameters():
        p.requires_grad_(n == "slow")
    train = [move(ep, dev) for ep in normal_eps(cards, 4000, 192)]
    train += [move(ep, dev) for ep, _, _ in overwrite_eps(cards, 11000, 64)]
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-5)
    losses = []; t0 = time.time()
    for step in range(1, 21):
        ep = train[(step - 1) % len(train)]
        o = model.run(ep, "full", write_nsml=False)
        loss = (o["class_loss"] + o["mem_loss"] + o["key_loss"] + o["value_loss"]
                + 2.0 * F.cross_entropy(o["pointer_logits"].unsqueeze(0), o["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 10, 20):
            print("STEP", step, "loss", round(losses[-1], 4), "slow_norm",
                  round(float(model.slow.norm()), 4), flush=True)
    base_same = all(torch.equal(model.state_dict()[k].detach().cpu(), base0[k]) for k in base0)
    fast_same = bool(torch.equal(model.fast.detach().cpu(), fast0))
    slow_changed = not bool(torch.equal(model.slow.detach().cpu(), slow0))
    pages_same = bool(torch.equal(model.nsml_pages[:count0].detach().cpu(), pages0))
    after = {"overwrite": eval_ow(model, ow_eval, dev), "normal": eval_normal(model, norm_eval, dev)}
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    res = {"note": "Diagnostic only: T4r2b slow-only replay 20 steps lr=1e-5 on qfix12 mixed 3:1 normal/overwrite; mem_field excluded from base check; NOT full T4/20M completion/factory; no release",
           "before": before, "after": after, "count": count0,
           "base_unchanged": bool(base_same), "fast_unchanged": fast_same,
           "slow_changed": slow_changed, "nsml_pages_unchanged": pages_same,
           "slow_norm_before": round(float(slow0.norm()), 4),
           "slow_norm_after": round(float(model.slow.norm()), 4),
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "total_s": round(time.time() - t0, 1),
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
