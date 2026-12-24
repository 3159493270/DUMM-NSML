# -*- coding: utf-8 -*-
"""DLMPA-S1d: does grown-unit mask actually affect forward? Train S1c model, then ablate active mask.
Pre-registered: DLMPA-S1d-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_s1c_12class as S1C

OUT = os.path.join(HERE, "dlmpa_s1d_results.json")
SEEDS = S1C.SEEDS
H0 = S1C.H0


@torch.no_grad()
def eval_with_mask(m, mask, phase_id, mapping, device):
    old = m.region.active.clone()
    m.region.active.copy_(mask)
    m.eval(); ok = 0; tot = 0
    for cls in range(S1C.NCLS):
        for mod, toks in S1C.TEST[cls]:
            x = torch.tensor([[mod] + list(toks)[:16] + [phase_id]], dtype=torch.long, device=device)
            pred = int(m(x)[0][0].argmax())
            ok += int(pred == mapping[cls]); tot += 1
    m.region.active.copy_(old)
    return round(ok / tot, 4)


@torch.no_grad()
def logits_with_mask(m, mask, ids):
    old = m.region.active.clone()
    m.region.active.copy_(mask)
    out = m(ids)[0]
    m.region.active.copy_(old)
    return out


def run(seed, device):
    torch.manual_seed(seed)
    m = S1C.StructuralMLP(plastic=True).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=S1C.LR)
    maps = [torch.randperm(S1C.NCLS, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    for pi, (pid, mapping) in enumerate(zip(S1C.PHASES, maps)):
        gen = torch.Generator().manual_seed(seed + 5000 + pi)
        Xp, Yp = S1C.make_batch([mapping], [pid], 64, gen); Xp = Xp.to(device); Yp = Yp.to(device)
        m.eval()
        with torch.no_grad(): pre_loss = float(F.cross_entropy(m(Xp)[0], Yp))
        if pre_loss > .05: m.grow()
        m.train()
        for step in range(S1C.STEPS):
            gen = torch.Generator().manual_seed(seed + 100000 * pi + step)
            if pi > 0:
                Xc, Yc = S1C.make_batch([mapping], [pid], S1C.BATCH // 2, gen)
                old = torch.randint(0, pi, (1,), generator=torch.Generator().manual_seed(seed + 200000 + step)).item()
                Xo, Yo = S1C.make_batch([maps[old]], [S1C.PHASES[old]], S1C.BATCH // 2, gen)
                X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
            else:
                X, Y = S1C.make_batch([mapping], [pid], S1C.BATCH, gen); X = X.to(device); Y = Y.to(device)
            logits, h = m(X)
            loss = F.cross_entropy(logits, Y)
            opt.zero_grad(); loss.backward(); opt.step(); m.observe(h.detach())
        m.prune()
    m.eval()
    idx = torch.arange(S1C.HMAX, device=device)
    full_mask = m.region.active.clone()
    init_mask = full_mask & (idx < H0)
    new_mask = full_mask & (idx >= H0)
    # same test batch for logits comparison
    g = torch.Generator().manual_seed(7777); ids, _ = S1C.make_batch([maps[0]], [S1C.PHASES[0]], 64, g); ids = ids.to(device)
    lfull = logits_with_mask(m, full_mask, ids)
    linit = logits_with_mask(m, init_mask, ids)
    maxdiff = float((lfull - linit).abs().max().detach().cpu())
    full_mean = sum(eval_with_mask(m, full_mask, S1C.PHASES[j], maps[j], device) for j in range(3)) / 3
    init_mean = sum(eval_with_mask(m, init_mask, S1C.PHASES[j], maps[j], device) for j in range(3)) / 3
    new_mean = sum(eval_with_mask(m, new_mask, S1C.PHASES[j], maps[j], device) for j in range(3)) / 3
    return {"seed": seed, "full_mean_ABC": round(full_mean, 4), "init_only_mean_ABC": round(init_mean, 4),
            "new_only_mean_ABC": round(new_mean, 4), "max_logits_diff_full_vs_init": maxdiff,
            "active_count": int(full_mask.sum().item()), "init_active_count": int(init_mask.sum().item()),
            "new_active_count": int(new_mask.sum().item()),
            "growth_used": bool(maxdiff > 1e-6 or abs(full_mean - init_mean) > 1e-9)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-S1d grown-unit forward ablation; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-S1d-预注册-20261221.md", "device": str(device), "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = run(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["growth_used"] for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
