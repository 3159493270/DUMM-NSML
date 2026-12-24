# -*- coding: utf-8 -*-
"""Scale-20M DML 600-step diagnostic: one seed, 26.8M T3U + DGRU on 6800XT/DML.
Not capability training / not full 20M. Records loss, small post-train eval, ckpt.
"""
import json, os, random, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20263401
OUT = os.path.join(HERE, f"scale20m_base_seed{SEED}_results.json")


class DGRU(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.D = g.hidden_size
        self.weight_ih = nn.Parameter(g.weight_ih_l0.detach().clone())
        self.weight_hh = nn.Parameter(g.weight_hh_l0.detach().clone())
        self.bias_ih = nn.Parameter(g.bias_ih_l0.detach().clone())
        self.bias_hh = nn.Parameter(g.bias_hh_l0.detach().clone())

    def forward(self, x):
        B, L, D = x.shape
        h = torch.zeros(B, self.D, device=x.device, dtype=x.dtype)
        out = []
        for t in range(L):
            gi = F.linear(x[:, t, :], self.weight_ih, self.bias_ih)
            gh = F.linear(h, self.weight_hh, self.bias_hh)
            r = torch.sigmoid(gi[:, :D] + gh[:, :D])
            z = torch.sigmoid(gi[:, D:2 * D] + gh[:, D:2 * D])
            n = torch.tanh(gi[:, 2 * D:] + r * gh[:, 2 * D:])
            h = (1 - z) * n + z * h
            out.append(h)
        return torch.stack(out, 1), None


def main():
    N.D = 1280
    torch.set_num_threads(6)
    dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    torch.manual_seed(SEED); random.seed(SEED)
    model = tr.T3U()
    total = sum(p.numel() for p in model.parameters())
    model.gru = DGRU(model.gru)
    model = model.to(dev)
    slow_before = model.slow.detach().clone()
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
    model.train()
    losses = []; times = []
    t_all = time.time()
    for step in range(1, 601):
        ph = ("A", "B", "C")[(step - 1) % 3]
        ep = tr.build_unified(cards, (step // 3 + SEED) % 200, ph, SEED)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        t = time.time()
        out = model.run(ep, control="full")
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.item())); times.append(time.time() - t)
        if step in (1, 150, 300, 450, 600):
            print("STEP", step, "loss", round(losses[-1], 4), "time", round(times[-1], 2), flush=True)
    grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    slow_changed = not torch.equal(model.slow.detach().cpu(), slow_before.cpu())
    count = int(model.nsml_count.item())
    state_has = all(k in model.state_dict() for k in
                    ("nsml_pages", "nsml_count", "arc_q.weight", "arc_slot.weight", "arc_head.weight"))
    # small eval on DML (phase A, 4 modalities x 2)
    model.eval(); class_acc = {}; pok = ptotal = mem_ok = mem_total = 0
    kw = vw = 0.0; total_n = 0
    with torch.no_grad():
        for mod in range(4):
            cok = ctotal = 0
            for i in range(2):
                c = i % 4
                ep = tr.build_unified(cards, 3000 + i, "A", SEED, modality=mod, cls=c)
                ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
                o = model.run(ep, control="full")
                cok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1]); ctotal += 1
                pok += int(o["pointer_logits"].argmax(-1) == ep["block_idx"]); ptotal += 1
                qpos = ep["mem_query_pos"]
                mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][qpos]); mem_total += 1
                kw += float(o["key_acc"]); vw += float(o["value_acc"]); total_n += 1
            class_acc[mod] = round(cok / max(1, ctotal), 4)
    run_ok = (all(torch.isfinite(torch.tensor(losses)).tolist()) and grads_ok
              and slow_changed and count == 600 and state_has)
    ckpt_path = os.path.join(HERE, f"scale20m_base_seed{SEED}.pt")
    torch.save({"seed": SEED, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, ckpt_path)
    res = {"note": f"Scale-20M DML 600-step independent base seed {SEED}, 26.8M T3U+DGRU; NOT full training/capability/20M completion/factory; no release",
           "params": total, "device": dml.device_name(0) if hasattr(dml, "device_name") else "dml",
           "losses_at": [1, 150, 300, 450, 600],
           "losses": [round(losses[i - 1], 4) for i in (1, 150, 300, 450, 600)],
           "mean_step_time": round(sum(times) / len(times), 3), "total_s": round(time.time() - t_all, 1),
           "grads_finite": grads_ok, "slow_changed": slow_changed, "nsml_count": count,
           "state_has": state_has, "run_ok": run_ok,
           "checkpoint": os.path.basename(ckpt_path), "checkpoint_bytes": os.path.getsize(ckpt_path),
           "eval": {"class_acc": class_acc, "pointer_acc": round(pok / max(1, ptotal), 4),
                    "mem_acc": round(mem_ok / max(1, mem_total), 4),
                    "key_acc": round(kw / max(1, total_n), 4),
                    "value_acc": round(vw / max(1, total_n), 4), "n_per_mod": 2},
           "passed": run_ok}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
