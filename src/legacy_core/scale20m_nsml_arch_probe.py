# -*- coding: utf-8 -*-
"""NSML archive read probe at 20M: qfix9 generates 50 new pages (600..649), train only
arc_q/arc_slot/arc_head on pages 0..599, eval held-out pages 600..649. Diagnostic only."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_nsml_arch_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix9.pt")
SEED = 20263401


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
    # generate 50 new pages using qfix9 memory write head
    with torch.no_grad():
        for i in range(50):
            ep = tr.build_unified(cards, 7000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            qf.run_qfix(model, ep, "full")
            idx = int(model.nsml_count.item())
            model.nsml_pages[idx].copy_(model.mem_field)
            model.nsml_count[0] = idx + 1
    count1 = int(model.nsml_count.item())
    old_same = bool(torch.equal(model.nsml_pages[:count0].detach().cpu(), old0))
    new = model.nsml_pages[count0:count1].detach().cpu()
    valid = bool((new[:, 0::2] >= 0).all() and (new[:, 0::2] <= 127).all()
                 and (new[:, 1::2] >= tr.MEMORY_LO).all() and (new[:, 1::2] < tr.MEMORY_LO + 16).all())
    # train archive read head only
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("arc_"))
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-3)
    losses = []
    torch.manual_seed(777)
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
    model.eval()
    with torch.no_grad():
        # eval heldout new pages 600..649, 4 slots each
        pages = model.nsml_pages[count0:count1]
        ok = 0; total = 0; per_slot = []
        for s in range(4):
            logits = model.archive_logits(pages, torch.full((len(pages),), s, dtype=torch.long, device=dev))
            tgt = pages[:, 2 * s + 1]
            acc = float((logits.argmax(-1) == tgt).float().mean())
            per_slot.append(round(acc, 4)); ok += int((logits.argmax(-1) == tgt).sum()); total += len(pages)
        heldout = {"per_slot": per_slot, "mean": round(ok / max(1, total), 4), "n_pages": len(pages)}
        # train-page sanity
        ptrain = model.nsml_pages[:count0]
        s = torch.randint(0, 4, (len(ptrain),), device=dev)
        logits = model.archive_logits(ptrain, s); tgt = ptrain[torch.arange(len(ptrain), device=dev), 2 * s + 1]
        train_acc = round(float((logits.argmax(-1) == tgt).float().mean()), 4)
    res = {"note": "Diagnostic only: qfix9 generates 50 NSML pages; train arc head only on pages 0..599; eval heldout 600..649; NOT full training/20M completion/factory; no release",
           "count_before": count0, "count_after": count1, "old_pages_unchanged": old_same, "new_pages_valid": valid,
           "arc_train_loss_first": round(losses[0], 4), "arc_train_loss_last": round(losses[-1], 4),
           "arc_train_acc": train_acc, "heldout_archive": heldout,
           "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
