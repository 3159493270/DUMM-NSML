# -*- coding: utf-8 -*-
"""native_gate2_diag.py: Gate 2 diagnostic (NOT a gate) — replicate A seed 20261221,
save checkpoint, per-query predictions, per-question confusion and slot attention.
No gate status changed; no comments posted; CPU only."""
import json, os, sys, time, math
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from native_field_multikey import FieldDynMultiKey

QFILE = os.path.join(os.path.dirname(HERE), "教材", "qa_家谱与来历.json")
OUT = os.path.join(HERE, "native_gate2_diag_results.json")
CKPT = os.path.join(HERE, "ckpt_gate2_diag")
SEED = 20261221; N = 16; K = 32; BQ = 4; STEPS = 700; EVAL_EP = 50


def load_data():
    qs = json.load(open(QFILE, encoding="utf-8"))["questions"][:N]
    keys = []
    meta = []
    for q in qs:
        b = list(q["q"].encode("utf-8"))
        padded = (b + [0] * K)[:K]
        keys.append(padded)
        meta.append({"id": q["id"], "q": q["q"], "utf8_len": len(b),
                     "pad": padded.count(0), "truncated": len(b) > K})
    return torch.tensor(keys, dtype=torch.long), meta


KEYS, META = load_data()


def episode(g):
    vals = torch.randperm(N, generator=g) + 128
    field = torch.cat([KEYS, vals.unsqueeze(1)], dim=1).reshape(-1)
    qi = torch.randint(0, N, (BQ,), generator=g)
    return field, KEYS[qi], vals[qi] - 128, qi, vals


def slot_attention(m, field, q):
    Kk = m.key_len
    slots = field[:N * (Kk + 1)].view(N, Kk + 1)
    with torch.no_grad():
        keys = m.embed(slots[:, :Kk]).mean(dim=1)
        qv = m.embed(q).mean(dim=0, keepdim=True)
        scores = (qv @ keys.t()) / math.sqrt(qv.shape[-1])
        attn = torch.softmax(scores, dim=-1)[0]
    return attn


def main():
    os.makedirs(CKPT, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(SEED)
    m = FieldDynMultiKey(K)
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    g = torch.Generator().manual_seed(SEED + 11)
    for step in range(1, STEPS + 1):
        field, qkeys, targets, _, _ = episode(g)
        m.field_ids = field
        ls = []
        for j in range(BQ):
            lg = m._op_multi(qkeys[j], True, True)[-1]
            ls.append(F.cross_entropy(lg[128:144][None], targets[j][None]))
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    train_s = round(time.time() - t0, 2)
    torch.save({"seed": SEED, "model": m.state_dict(), "questions": META},
               os.path.join(CKPT, f"seed{SEED}.pt"))
    m.eval()

    per_q_full = [0] * N; per_q_off = [0] * N; per_q_n = [0] * N
    conf_full = [[0] * N for _ in range(N)]
    conf_off = [[0] * N for _ in range(N)]
    records = []
    attn_top1_ok = 0; attn_masses_correct = []; attn_ent = []
    full_ok = off_ok = total = 0
    ge = torch.Generator().manual_seed(SEED + 99)
    with torch.no_grad():
        for ep in range(EVAL_EP):
            field, qkeys, targets, qi, vals = episode(ge)
            m.field_ids = field
            slot_of_class = [0] * N
            for s in range(N):
                slot_of_class[int(vals[s]) - 128] = s
            for j in range(BQ):
                q = qkeys[j]; tgt = int(targets[j]); target_slot = int(qi[j])
                lg = m._op_multi(q, True, True)[-1]
                pred = int(torch.argmax(lg[128:144]))
                pred_slot = slot_of_class[pred]
                ok = int(pred == tgt)
                lg_off = m._op_multi(q, True, False)[-1]
                pred_off = int(torch.argmax(lg_off[128:144]))
                ok_off = int(pred_off == tgt)
                attn = slot_attention(m, field, q)
                top1 = int(torch.argmax(attn))
                mass = float(attn[target_slot])
                ent = float(-(attn * torch.log(attn + 1e-12)).sum())
                full_ok += ok; off_ok += ok_off; total += 1
                per_q_full[target_slot] += ok; per_q_off[target_slot] += ok_off; per_q_n[target_slot] += 1
                conf_full[target_slot][pred_slot] += 1
                conf_off[target_slot][slot_of_class[pred_off]] += 1
                attn_top1_ok += int(top1 == target_slot)
                attn_masses_correct.append(mass); attn_ent.append(ent)
                records.append({"ep": ep, "slot": target_slot, "target": tgt,
                                "pred": pred, "pred_slot": pred_slot, "full_ok": ok,
                                "pred_off": pred_off, "off_ok": ok_off,
                                "attn_top1": top1, "attn_top1_ok": int(top1 == target_slot),
                                "attn_mass_correct": round(mass, 6), "attn_entropy": round(ent, 6)})
    per_q = []
    for i in range(N):
        per_q.append({**META[i], "n": per_q_n[i], "full_acc": round(per_q_full[i] / max(per_q_n[i], 1), 4),
                      "off_acc": round(per_q_off[i] / max(per_q_n[i], 1), 4),
                      "confused_with": sorted([(j, conf_full[i][j]) for j in range(N) if j != i and conf_full[i][j]],
                                              key=lambda x: -x[1])[:3]})
    def corr(xs, ys):
        n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
        return round(num / den, 4) if den else None
    res = {
        "note": "Gate 2 diagnostic (NOT a gate); A seed 20261221 only; no gate status changed; no comments posted",
        "seed": SEED, "task": {"slots": N, "key_len": K, "queries": BQ, "steps": STEPS, "eval_episodes": EVAL_EP},
        "params": sum(p.numel() for p in m.parameters()), "active": int(m.dyn_active.sum()),
        "train_elapsed_s": train_s, "eval_elapsed_s": round(time.time() - t0 - train_s, 2),
        "loss_first": round(losses[0], 4), "loss_last100": round(sum(losses[-100:]) / 100, 4),
        "A_full": round(full_ok / total, 4), "A_memoff": round(off_ok / total, 4),
        "total_queries": total,
        "attention": {"top1_slot_acc": round(attn_top1_ok / total, 4),
                      "mean_correct_slot_mass": round(sum(attn_masses_correct) / len(attn_masses_correct), 4),
                      "mean_entropy": round(sum(attn_ent) / len(attn_ent), 4)},
        "per_question": per_q,
        "confusion_full": conf_full,
        "confusion_memoff": conf_off,
        "correlations": {"pad_vs_full_acc": corr([x["pad"] for x in per_q], [x["full_acc"] for x in per_q]),
                         "utf8_len_vs_full_acc": corr([x["utf8_len"] for x in per_q], [x["full_acc"] for x in per_q])},
        "records": records,
    }
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("A_full", "A_memoff", "attention", "correlations")}, ensure_ascii=False), flush=True)
    print("PER_Q", json.dumps([(x["id"], x["full_acc"], x["pad"]) for x in per_q], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
