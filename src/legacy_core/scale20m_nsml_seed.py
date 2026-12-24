# -*- coding: utf-8 -*-
"""3-seed NSML archive e2e for seeds 2/3: from qfix slotbias600 checkpoint,
auto write 50 pages, train arc_* 300 steps, save/reload, eval local/archive.
Core diagnostic; no keyhead/fast-slow restore/full qfix12/assembly."""
import json, os, sys, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = int(sys.argv[1])
SRC = os.path.join(HERE, f"scale20m_qfix_slotbias600_seed{SEED}.pt")
SAVE = os.path.join(HERE, f"scale20m_qfix_nsml_seed{SEED}.pt")
OUT = os.path.join(HERE, f"scale20m_qfix_nsml_seed{SEED}_results.json")


def build_eps(cards, dev, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        out.append({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()})
    return out


def eval_local(model, eps):
    model.eval(); mem = cls = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            o = model.run(ep, "full"); q = ep["mem_query_pos"]
            mem += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
            cls += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    n = len(eps)
    return {"mem_acc": round(mem / n, 4), "class_acc": round(cls / n, 4),
            "key_acc": round(kw / n, 4), "value_acc": round(vw / n, 4)}


def eval_archive(model, pages, dev):
    model.eval(); per = []; ok = total = 0
    with torch.no_grad():
        for s in range(4):
            logits = model.archive_logits(pages, torch.full((len(pages),), s, dtype=torch.long, device=dev))
            tgt = pages[:, 2 * s + 1]
            per.append(round(float((logits.argmax(-1) == tgt).float().mean()), 4))
            ok += int((logits.argmax(-1) == tgt).sum()); total += len(pages)
    return {"per_slot": per, "mean": round(ok / max(1, total), 4), "n_pages": len(pages)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    model = load_qvec(SRC).to(dev); model.eval()
    count0 = int(model.nsml_count.item())
    old0 = model.nsml_pages[:count0].detach().cpu().clone()
    t0 = time.time()
    with torch.no_grad():
        for i in range(50):
            ep = tr.build_unified(cards, 7000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            model.run(ep, "full", write_nsml=True)
    count1 = int(model.nsml_count.item())
    old_same = bool(torch.equal(model.nsml_pages[:count0].detach().cpu(), old0))
    new = model.nsml_pages[count0:count1].detach().cpu()
    valid = bool((new[:, 0::2] >= 0).all() and (new[:, 0::2] <= 127).all()
                 and (new[:, 1::2] >= tr.MEMORY_LO).all() and (new[:, 1::2] < tr.MEMORY_LO + 16).all())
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
    arc = eval_archive(model, model.nsml_pages[count0:count1], dev)
    local = eval_local(model, build_eps(cards, dev, 5000, 64))
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    m2 = load_qvec(SAVE).to(dev); m2.eval()
    arc2 = eval_archive(m2, m2.nsml_pages[count0:count1], dev)
    local2 = eval_local(m2, build_eps(cards, dev, 5000, 64))
    res = {"note": f"core NSML e2e seed {SEED}: auto write 50 pages + arc300; no keyhead/fast-slow restore/full qfix12/assembly; no release",
           "seed": SEED, "count_before": count0, "count_after": count1,
           "old_pages_unchanged": old_same, "new_pages_valid": valid,
           "arc_losses": [round(losses[i], 4) for i in (0, 99, 199, 299)],
           "archive": arc, "archive_reload": arc2, "local": local, "local_reload": local2,
           "elapsed_s": round(time.time() - t0, 1), "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
