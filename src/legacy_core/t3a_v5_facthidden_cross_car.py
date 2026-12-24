# -*- coding: utf-8 -*-
"""t3a_v5_facthidden_cross_car.py — fact-hidden car + T2d cross-session.
Write memory, save state_dict (incl. mem_field), new model load, query from
memory only (no facts). v12 TRAIN; 3 seeds x 1500; NOT formal T2d/T3a; not 6.8M.
"""
import json, math, os, random, time, torch
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_video_car import build_video_episode, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards, MQ, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_facthidden_cross_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]


def query_mem(model, qk):
    mem = model.mem_field
    n = int(mem.numel())
    ids = torch.cat([mem, torch.tensor([MQ, int(qk)], dtype=torch.long)])
    types = torch.tensor([(T_MEMORY_KEY if i % 2 == 0 else T_MEMORY_VALUE) for i in range(n)] + [T_MEMORY_QUERY, T_MEMORY_QUERY], dtype=torch.long)
    pos = torch.arange(ids.numel(), dtype=torch.long)
    h = model.backbone_h(ids, types, pos, type_zero=False)
    q = h[-1]
    read = model.reader(q.unsqueeze(0), h[:n].unsqueeze(0))[0]
    ek = model.embed(mem[0::2]); ev = model.embed(mem[1::2])
    alpha = torch.softmax((q[None] @ ek.t()) / math.sqrt(model.d), dim=-1)
    gated = (alpha @ ev)[0]
    last = q + read + gated + q @ model.fast + q @ model.slow
    return model.head(last)


def cross_eval(model, cards, seed, phase, n=10):
    model.eval(); ok = total = 0
    with torch.no_grad():
        for i in range(n):
            ep = build_video_episode(cards, 1000 + i, phase, seed)
            model.run(ep)  # writes current memory and sets mem_field
            qk = int(ep["input_ids"][-1]); tgt = int(ep["target_ids"][-1])
            sd = model.state_dict()
            m2 = T3AFactHiddenCar()
            m2.mem_field = torch.zeros_like(model.mem_field)
            m2.load_state_dict(sd); m2.eval()
            pred = int(query_mem(m2, qk).argmax())
            ok += int(pred == tgt); total += 1
    return round(ok / max(1, total), 4), total


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a fact-hidden car + T2d cross-session query from saved mem_field; v12 TRAIN; 3 seeds x 1500; NOT formal T2d/T3a",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AFactHiddenCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_video_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        cross = {ph: cross_eval(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed,
                            "params": sum(p.numel() for p in model.parameters()),
                            "cross_acc": {ph: cross[ph][0] for ph in cross},
                            "cross_n": {ph: cross[ph][1] for ph in cross},
                            "mem_field_state": "mem_field" in model.state_dict(),
                            "fast_state": "fast" in model.state_dict(),
                            "slow_state": "slow" in model.state_dict()})
        print("SEED", seed, "cross", {ph: cross[ph][0] for ph in cross}, flush=True)
    res["mean_cross"] = {ph: round(sum(r["cross_acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_cross": res["mean_cross"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
