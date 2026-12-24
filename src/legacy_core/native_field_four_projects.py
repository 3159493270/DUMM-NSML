# -*- coding: utf-8 -*-
"""native_field_four_projects.py: four projects (摸底/喂养/教育/测试) on NativeFieldDyn v0.2.
One model, one internal field; 4 modalities; dynamic neurons; train stream/dev split; 3 seeds; CPU.
Pre-registered: DLMPA-FourProjects-预注册-20261221.md."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_unified_dyn as D

OUT = os.path.join(HERE, "native_field_four_projects_results.json")
SEEDS = [20261221, 20261222, 20261223]
CYCLES, STEPS_PER_CYCLE, CHUNK, CONTEXT = 12, 250, 64, 64
MOD_TAG = {N.TAG_IMAGE: "image", N.TAG_MUSIC: "music", N.TAG_VIDEO: "video", N.TAG_TEXT: "text"}


def eval_seqs(m, seqs, device):
    m.eval()
    out = {}
    with torch.no_grad():
        for seq in seqs:
            tag = seq[0]; mod = MOD_TAG.get(tag, str(tag))
            t = torch.tensor(seq[:CHUNK], dtype=torch.long, device=device)
            if len(t) < 2: continue
            m.field_ids = torch.zeros(0, dtype=torch.long)
            lg, tg = m.eval_chunk(t)
            loss = float(F.cross_entropy(lg, tg)); acc = float((lg.argmax(-1) == tg).float().mean())
            r = out.setdefault(mod, {"loss": 0.0, "acc": 0.0, "n": 0})
            r["loss"] += loss; r["acc"] += acc; r["n"] += 1
    for r in out.values():
        r["loss"] = round(r["loss"] / r["n"], 4); r["acc"] = round(r["acc"] / r["n"], 4)
    overall_loss = round(sum(r["loss"] * r["n"] for r in out.values()) / max(1, sum(r["n"] for r in out.values())), 4)
    overall_acc = round(sum(r["acc"] * r["n"] for r in out.values()) / max(1, sum(r["n"] for r in out.values())), 4)
    return {"overall_loss": overall_loss, "overall_token_acc": overall_acc, "per_mod": out}


def main():
    device = torch.device("cpu")
    train_seqs = N.build_train()
    train_data = torch.tensor([t for s in train_seqs for t in s], dtype=torch.long)
    dev_seqs = D.build_dev()
    # 摸底 probe: 16 train sequences per modality (fixed)
    probe = []
    for tag in (N.TAG_IMAGE, N.TAG_MUSIC, N.TAG_VIDEO, N.TAG_TEXT):
        probe += [s for s in train_seqs if s and s[0] == tag][:16]
    print("train_tokens", len(train_data), "dev_seqs", len(dev_seqs), "probe_seqs", len(probe), flush=True)
    res = {"note": "Four projects on one NativeFieldDyn model: baseline(train probe)/feed+educate(train stream)/test(frozen dev); dynamic neurons; 3 seeds; smoke test",
           "pre_registration": "DLMPA-FourProjects-预注册-20261221.md",
           "device": str(device), "seeds": SEEDS, "cycles": CYCLES, "steps_per_cycle": STEPS_PER_CYCLE,
           "chunk": CHUNK, "modalities": ["image", "music", "video", "text"],
           "train_tokens": int(train_data.shape[0]), "dev_seqs": len(dev_seqs), "probe_seqs": len(probe),
           "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m = D.NativeFieldDyn().to(device)
        opt = torch.optim.Adam(m.parameters(), lr=N.LR)
        seen_version = m.param_version
        pos = 0; run = {"seed": seed, "cycles": [], "feed_tokens": 0, "educate_steps": 0,
                        "loss_first": None, "loss_last": None}
        for cyc in range(1, CYCLES + 1):
            # 摸底（train probe）
            base = eval_seqs(m, probe, device)
            # 喂养 + 教育
            m.train(); losses = []
            for _ in range(STEPS_PER_CYCLE):
                if pos + CHUNK > len(train_data):
                    pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
                chunk = train_data[pos:pos + CHUNK]; pos += CHUNK
                logits, target = m.train_chunk(chunk)      # 喂养：追加 field；教育：同场读
                loss = F.cross_entropy(logits, target)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                if m.param_version != seen_version:
                    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen_version = m.param_version
                losses.append(float(loss.detach())); run["feed_tokens"] += len(chunk); run["educate_steps"] += 1
            if run["loss_first"] is None: run["loss_first"] = round(losses[0], 4)
            run["loss_last"] = round(sum(losses[-50:]) / 50, 4)
            # 测试（frozen dev）
            test = eval_seqs(m, dev_seqs, device)
            entry = {"cycle": cyc, "baseline_probe": base, "test": test,
                     "active_neurons": int(m.dyn_active.sum()),
                     "total_neurons_bank": int(m.dyn_in.shape[0]),
                     "active_synapses": int(m.dyn_active.sum()) * (2 * N.D),
                     "grow_events": m.grow_events, "prune_events": m.prune_events,
                     "field_tokens": int(m.field_ids.numel()),
                     "feed_tokens_total": run["feed_tokens"], "educate_steps_total": run["educate_steps"]}
            run["cycles"].append(entry)
            print(f"seed {seed} cyc {cyc} base_loss {base['overall_loss']} test_loss {test['overall_loss']} test_acc {test['overall_token_acc']} active {entry['active_neurons']} grow {m.grow_events} prune {m.prune_events}", flush=True)
        run["state_dict_has_field_ids"] = "field_ids" in m.state_dict()
        run["state_dict_has_dyn_active"] = "dyn_active" in m.state_dict()
        run["no_upper_limit"] = True
        res["runs"].append(run)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"seeds": SEEDS, "runs": [{"seed": r["seed"],
        "first_loss": r["loss_first"], "last_loss": r["loss_last"],
        "cycles": [{"cycle": e["cycle"], "baseline_loss": e["baseline_probe"]["overall_loss"],
                    "test_loss": e["test"]["overall_loss"], "test_acc": e["test"]["overall_token_acc"],
                    "active_neurons": e["active_neurons"], "grow": e["grow_events"], "prune": e["prune_events"]}
                   for e in r["cycles"]]} for r in res["runs"]]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
