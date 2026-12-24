# -*- coding: utf-8 -*-
"""T4r slow-only replay at 20M: from qfix11, eval mode, train slow only 50 steps on
old 256 train episodes; check base/fast/pages unchanged and 64 heldout eval.
Diagnostic only; not full T4/20M completion/factory."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_t4r_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix11.pt")
SAVE = os.path.join(HERE, "scale20m_t4r.pt")
SEED = 20263401


def make_eps(cards, dev, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        out.append(ep)
    return out


def evaluate(model, eps):
    model.eval()
    with torch.no_grad():
        mem_ok = cls_ok = 0; kw = vw = 0.0
        for ep in eps:
            o = qf.run_qfix(model, ep, "full"); q = ep["mem_query_pos"]
            mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
            cls_ok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    return {"mem_acc": round(mem_ok / len(eps), 4), "class_acc": round(cls_ok / len(eps), 4),
            "key_acc": round(kw / len(eps), 4), "value_acc": round(vw / len(eps), 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev); model.eval()
    eval_eps = make_eps(cards, dev, 5000, 64)
    train_eps = make_eps(cards, dev, 4000, 256)
    before = evaluate(model, eval_eps)
    count0 = int(model.nsml_count.item())
    pages0 = model.nsml_pages[:count0].detach().cpu().clone()
    base0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
             if not k.startswith("slow") and not k.startswith("fast")}
    fast0 = model.fast.detach().cpu().clone(); slow0 = model.slow.detach().cpu().clone()
    for n, p in model.named_parameters():
        p.requires_grad_(n == "slow")
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-4)
    losses = []; t0 = time.time()
    for step in range(1, 51):
        ep = train_eps[(step - 1) % len(train_eps)]
        out = qf.run_qfix(model, ep, "full")
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 25, 50):
            print("STEP", step, "loss", round(losses[-1], 4), flush=True)
    after = evaluate(model, eval_eps)
    base_same = all(torch.equal(model.state_dict()[k].detach().cpu(), v) for k, v in base0.items())
    fast_same = bool(torch.equal(model.fast.detach().cpu(), fast0))
    slow_changed = not bool(torch.equal(model.slow.detach().cpu(), slow0))
    pages_same = bool(torch.equal(model.nsml_pages[:count0].detach().cpu(), pages0))
    count1 = int(model.nsml_count.item())
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    res = {"note": "Diagnostic only: T4r slow-only replay 50 steps from qfix11, eval mode, base/fast/pages unchanged; NOT full T4/20M completion/factory; no release",
           "before": before, "after": after, "base_unchanged": base_same, "fast_unchanged": fast_same,
           "slow_changed": slow_changed, "nsml_pages_unchanged": pages_same,
           "slow_norm_before": round(float(slow0.norm()), 4), "slow_norm_after": round(float(model.slow.norm()), 4),
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "count_before": count0, "count_after": count1,
           "total_s": round(time.time() - t0, 1), "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
