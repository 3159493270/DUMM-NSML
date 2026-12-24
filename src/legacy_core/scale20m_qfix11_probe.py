# -*- coding: utf-8 -*-
"""qfix11: from qfix10 (fast/slow restored), train all params except fast + auto NSML write 50 steps.
Diagnostic only; not full training/20M completion/factory."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_qfix11_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix10.pt")
SAVE = os.path.join(HERE, "scale20m_qfix11.pt")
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
    model = model.to(dev)
    model.eval()
    eval_eps = make_eps(cards, dev, 5000, 64)
    before = evaluate(model, eval_eps)
    count0 = int(model.nsml_count.item())
    old0 = model.nsml_pages[:count0].detach().cpu().clone()
    train_eps = make_eps(cards, dev, 4000, 256)
    for n, p in model.named_parameters():
        p.requires_grad_(n != "fast")
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-4)
    model.train()
    losses = []; t0 = time.time()
    for step in range(1, 51):
        ep = train_eps[(step - 1) % len(train_eps)]
        out = qf.run_qfix(model, ep, "full", write_nsml=True)
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 25, 50):
            print("STEP", step, "loss", round(losses[-1], 4), "count", int(model.nsml_count.item()), flush=True)
    count1 = int(model.nsml_count.item())
    old_same = bool(torch.equal(model.nsml_pages[:count0].detach().cpu(), old0))
    new = model.nsml_pages[count0:count1].detach().cpu()
    valid = bool((new[:, 0::2] >= 0).all() and (new[:, 0::2] <= 127).all()
                 and (new[:, 1::2] >= tr.MEMORY_LO).all() and (new[:, 1::2] < tr.MEMORY_LO + 16).all())
    after = evaluate(model, eval_eps)
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    res = {"note": "Diagnostic only: from qfix10, fast online + all other params + auto NSML write 50 steps; NOT full training/20M completion/factory; no release",
           "before": before, "after": after, "count_before": count0, "count_after": count1,
           "old_pages_unchanged": old_same, "new_pages_valid": valid,
           "fast_norm": round(float(model.fast.norm()), 4), "slow_norm": round(float(model.slow.norm()), 4),
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "total_s": round(time.time() - t0, 1),
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
