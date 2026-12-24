# -*- coding: utf-8 -*-
"""Continue qfix9 seed 200 more steps for variance diagnosis (seed1/3).
Same qvec/fast-slow-zero/256 train/64 eval/lr=1e-4; no slotbias. Diagnostic only."""
import json, os, sys, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = int(sys.argv[1])
SRC = os.path.join(HERE, f"scale20m_qfix9b_seed{SEED}.pt")
SAVE = os.path.join(HERE, f"scale20m_qfix9c_seed{SEED}.pt")
OUT = os.path.join(HERE, f"scale20m_qfix_continue600{SEED}_results.json")


def make_eps(cards, dev, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        out.append({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()})
    return out


def evaluate(model, eps):
    model.eval(); mem = cls = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            o = qf.run_qfix(model, ep, "full"); q = ep["mem_query_pos"]
            mem += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
            cls += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    n = len(eps)
    return {"mem_acc": round(mem / n, 4), "class_acc": round(cls / n, 4),
            "key_acc": round(kw / n, 4), "value_acc": round(vw / n, 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(SRC, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev)
    with torch.no_grad():
        model.fast.zero_(); model.slow.zero_()
    model.eval()
    train_eps = make_eps(cards, dev, 4000, 256)
    eval_eps = make_eps(cards, dev, 5000, 64)
    before = evaluate(model, eval_eps)
    for n, p in model.named_parameters():
        p.requires_grad_(n not in ("fast", "slow"))
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-4)
    losses = []; t0 = time.time()
    for step in range(1, 201):
        ep = train_eps[(step - 1) % len(train_eps)]
        out = qf.run_qfix(model, ep, "full")
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 100, 200):
            ev = evaluate(model, eval_eps)
            print("STEP", step, "loss", round(losses[-1], 4), "mem", ev["mem_acc"], "key", ev["key_acc"], flush=True)
    after = evaluate(model, eval_eps)
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, SAVE)
    res = {"note": f"Diagnostic only: qfix9 seed {SEED} continued 400->600 steps (no keyhead2/slotbias); NOT full 3-seed 600 protocol until all three done/full qfix12/20M completion/factory; no release",
           "seed": SEED, "before": before, "after": after,
           "losses": [round(losses[i], 4) for i in (0, 99, 199)],
           "total_s": round(time.time() - t0, 1),
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
