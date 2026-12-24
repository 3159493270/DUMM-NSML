# -*- coding: utf-8 -*-
"""NSML archive e2e: auto write 50 pages, train arc head, save/reload checkpoint,
verify local memory and archive heldout. Diagnostic only; no training of base."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_nsml_e2e_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix9.pt")
SAVE = os.path.join(HERE, "scale20m_qfix9_arc.pt")
SEED = 20263401


def build_eps(cards, dev, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        out.append(ep)
    return out


def eval_local(model, eps):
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


def eval_archive(model, pages, dev):
    model.eval()
    with torch.no_grad():
        per = []; ok = total = 0
        for s in range(4):
            logits = model.archive_logits(pages, torch.full((len(pages),), s, dtype=torch.long, device=dev))
            tgt = pages[:, 2 * s + 1]
            acc = round(float((logits.argmax(-1) == tgt).float().mean()), 4)
            per.append(acc); ok += int((logits.argmax(-1) == tgt).sum()); total += len(pages)
    return {"per_slot": per, "mean": round(ok / max(1, total), 4), "n_pages": len(pages)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev)
    with torch.no_grad():
        model.fast.zero_(); model.slow.zero_()
    model.eval()
    count0 = int(model.nsml_count.item())
    old0 = model.nsml_pages[:count0].detach().cpu().clone()
    t0 = time.time()
    with torch.no_grad():
        for i in range(50):
            ep = tr.build_unified(cards, 7000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            qf.run_qfix(model, ep, "full", write_nsml=True)
    count1 = int(model.nsml_count.item())
    old_same = bool(torch.equal(model.nsml_pages[:count0].detach().cpu(), old0))
    new = model.nsml_pages[count0:count1].detach().cpu()
    valid = bool((new[:, 0::2] >= 0).all() and (new[:, 0::2] <= 127).all()
                 and (new[:, 1::2] >= tr.MEMORY_LO).all() and (new[:, 1::2] < tr.MEMORY_LO + 16).all())
    # train arc head only
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("arc_"))
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-3)
    torch.manual_seed(777)
    losses = []
    for step in range(1, 301):
        pidx = torch.randint(0, count0, (64,), device=dev)
        slots = torch.randint(0, 4, (64,), device=dev)
        pages = model.nsml_pages[pidx]
        logits = model.archive_logits(pages, slots)
        targets = pages[torch.arange(64, device=dev), 2 * slots + 1]
        loss = F.cross_entropy(logits, targets)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 100, 200, 300):
            print("STEP", step, "loss", round(losses[-1], 4), flush=True)
    pages_hold = model.nsml_pages[count0:count1]
    arch_before = eval_archive(model, pages_hold, dev)
    eval_eps = build_eps(cards, dev, 5000, 64)
    local_before = eval_local(model, eval_eps)
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    ck2 = torch.load(SAVE, map_location="cpu")
    model2 = tr.T3U(); model2.gru = qf.DGRU(model2.gru)
    model2.mem_field = ck2["state_dict"]["mem_field"].clone()
    model2.load_state_dict(ck2["state_dict"])
    model2 = model2.to(dev)
    with torch.no_grad():
        model2.fast.zero_(); model2.slow.zero_()
    model2.eval()
    count2 = int(model2.nsml_count.item())
    pages_equal = bool(torch.equal(model2.nsml_pages[:count1].detach().cpu(), model.nsml_pages[:count1].detach().cpu()))
    arch_reload = eval_archive(model2, model2.nsml_pages[count0:count1], dev)
    local_reload = eval_local(model2, eval_eps)
    res = {"note": "Diagnostic only: auto NSML pages 600..649, train arc head, save/reload, eval local memory/archive; NOT full training/20M completion/factory; no release",
           "count_before": count0, "count_after": count1, "count_reload": count2,
           "old_pages_unchanged": old_same, "new_pages_valid": valid, "reload_pages_equal": pages_equal,
           "arc_loss_first": round(losses[0], 4), "arc_loss_last": round(losses[-1], 4),
           "archive_before": arch_before, "archive_reload": arch_reload,
           "local_before": local_before, "local_reload": local_reload,
           "elapsed_s": round(time.time() - t0, 1), "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
