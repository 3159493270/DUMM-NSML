# -*- coding: utf-8 -*-
"""T3l all-modal select read smoke: 1-layer TransformerEncoder backbone; four
blocks random order; cue at end; target class of cue-selected block last token;
1500 steps; 3 fresh seeds; NOT full T3/6.8M."""
import json, os, random, time, torch
import torch.nn as nn
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_audio_formal import load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import (_sin_pe, load_v12_train_cards, TAG_TEXT, TAG_IMAGE, TAG_MUSIC, TAG_VIDEO, EOS,
    T_SPECIAL, T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_VIDEO_RESERVED, T_AUDIO_RESERVED,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY, MW, MK, MV, MQ,
    MEMORY_LO, VALUE_POOL, PAD, T_PAD, TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, AUDIO_LO, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3l_allmodal_transformer_results.json")
SEEDS = [20261851, 20261852, 20261853]
T2_SEEDS = [20261861, 20261862, 20261863]
POS = 5
AUDIO_LEN = 16
VIDEO_BLOCK_LEN = 64


def build_all(cards, idx, phase, seed, modality=None, cls=None, slots=2):
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    mod = rng.randrange(4) if modality is None else modality
    c = rng.randrange(4) if cls is None else cls
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    vc = cards["video_cards"][idx % len(cards["video_cards"])]
    ac = cards["audio_cards"][idx % len(cards["audio_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]; tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]; it += [0] * (IMAGE_BLOCK_LEN - len(it))
    vt = [int(t) & 3 for t in vc.get("tokens", [])][:VIDEO_BLOCK_LEN]; vt += [0] * (VIDEO_BLOCK_LEN - len(vt))
    at = [int(t) & 7 for t in ac.get("tokens", [])][:AUDIO_LEN]; at += [0] * (AUDIO_LEN - len(at))
    others = [x for x in range(4) if x != c]
    tb[-1] = rng.choice(others); it[-1] = rng.choice(others)
    vt[-1] = rng.choice(others); at[-1] = rng.choice(others)
    if mod == 0:
        tb[-1] = c
    elif mod == 1:
        it[-1] = c
    elif mod == 2:
        vt[-1] = c
    else:
        at[-1] = c
    keys = rng.sample(range(0, 128), slots); vals = rng.sample(VALUE_POOL, slots)
    # blocks: selected modality is moved to after facts/memory, right before query
    blocks = [
        (TAG_TEXT, tb, T_TEXT_CONTEXT),
        (TAG_IMAGE, [261 + t for t in it], T_IMAGE_CONTEXT),
        (TAG_VIDEO, [VIDEO_LO + t for t in vt], T_VIDEO_RESERVED),
        (TAG_MUSIC, [AUDIO_LO + t for t in at], T_AUDIO_RESERVED),
    ]
    order = list(range(4)); rng.shuffle(order)
    ids, types = [], []
    for i in order:
        tag, data, typ = blocks[i]
        ids.append(tag); types.append(T_SPECIAL)
        ids += data; types += [typ] * len(data)
        ids.append(EOS); types.append(T_SPECIAL)
    write_pos, key_tg, val_tg, mem_key_pos, mem_val_pos = [], [], [], [], []
    for k, v in zip(keys, vals):
        ids += [MW, MK, k, MV, v]
        types += [T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_VALUE]
        write_pos.append(len(ids) - 1); key_tg.append(k); val_tg.append(v - MEMORY_LO)
        ids += [MW, MK]; types += [T_MEMORY_WRITE, T_MEMORY_KEY]
        mem_key_pos.append(len(ids) - 1); ids.append(PAD); types.append(T_MEMORY_KEY)
        ids += [MV]; types += [T_MEMORY_VALUE]
        mem_val_pos.append(len(ids) - 1)
        ids.append(PAD); types.append(T_MEMORY_VALUE)
    ids.append(MQ); types.append(T_MEMORY_QUERY)
    ids.append([TAG_TEXT, TAG_IMAGE, TAG_VIDEO, TAG_MUSIC][mod]); types.append(T_MEMORY_QUERY)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    target_ids[-1] = c
    loss_mask[-1] = True
    a_start = a_end = None
    return {"phase": phase, "idx": idx, "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long), "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool), "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "write_positions": torch.tensor(write_pos, dtype=torch.long),
            "mem_key_positions": torch.tensor(mem_key_pos, dtype=torch.long),
            "mem_value_positions": torch.tensor(mem_val_pos, dtype=torch.long),
            "key_targets": torch.tensor(key_tg, dtype=torch.long), "value_targets": torch.tensor(val_tg, dtype=torch.long),
            "modality": mod, "class": c, "audio_start": a_start, "audio_end": a_end}


def eval_all(model, cards, seed, phase, no_cue=False, n_per=8):
    model.eval(); acc = {}; kw = vw = 0.0; total_n = 0
    with torch.no_grad():
        for mod in range(4):
            ok = 0; total = 0
            for i in range(n_per):
                c = i % 4
                ep = build_all(cards, 3000 + i, phase, seed, modality=mod, cls=c)
                if no_cue:
                    ep["input_ids"][-1] = PAD
                    ep["type_ids"][-1] = T_PAD
                out = model.run(ep, control="full"); m = ep["loss_mask"]
                ok += int((out["logits"][m].argmax(-1) == ep["target_ids"][m]).sum()); total += int(ep["target_ids"][m].numel())
                kw += float(out["key_acc"]); vw += float(out["value_acc"]); total_n += 1
            acc[mod] = round(ok / max(1, total), 4)
    return acc, round(kw / max(1, total_n), 4), round(vw / max(1, total_n), 4)


class T3ATransformer(T3AFactHiddenCar):
    def __init__(self):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=self.d, nhead=4, dim_feedforward=4 * self.d, batch_first=True),
            num_layers=1)

    def backbone_h(self, input_ids, type_ids, pos_ids=None, type_zero=False):
        L = input_ids.shape[0]
        x = self.embed(input_ids)
        if not type_zero:
            t = type_ids.clamp(0, self.type_embed.num_embeddings - 1)
            x = x + self.type_embed(t)
        x = x + _sin_pe(L, self.d, x.device)
        return self.encoder(x.unsqueeze(0))[0]


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3c all-modal read smoke: one T3a 353k reads text/image/video/audio; POS=5 class 0..3; query cue modality; 3 seeds x1500; same-source v12; NOT full T3/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3ATransformer()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_all(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep, control="full")
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        full = {ph: eval_all(model, cards, seed, ph, False, 8) for ph in ("A", "B", "C")}
        nocue = {ph: eval_all(model, cards, seed, ph, True, 8) for ph in ("A", "B", "C")}
        row = {"seed": seed, "t2_seed": t2seed,
               "full": {ph: full[ph][0] for ph in full}, "no_cue": {ph: nocue[ph][0] for ph in nocue},
               "write_acc": {ph: [full[ph][1], full[ph][2]] for ph in full},
               "state_has_fast_slow": "fast" in model.state_dict() and "slow" in model.state_dict()}
        res["runs"].append(row)
        print("SEED", seed, "full", row["full"], "no_cue", row["no_cue"], flush=True)
    res["mean_full"] = {ph: {m: round(sum(r["full"][ph][m] for r in res["runs"]) / len(res["runs"]), 4)
                             for m in range(4)} for ph in ("A", "B", "C")}
    res["mean_no_cue"] = {ph: {m: round(sum(r["no_cue"][ph][m] for r in res["runs"]) / len(res["runs"]), 4)
                               for m in range(4)} for ph in ("A", "B", "C")}
    res["passed"] = (all(all(v >= 0.70 for v in res["runs"][i]["full"][ph].values()) for i in range(3) for ph in ("A", "B", "C"))
                     and all(all(v <= 0.40 for v in res["runs"][i]["no_cue"][ph].values()) for i in range(3) for ph in ("A", "B", "C")))
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"full": res["mean_full"], "no_cue": res["mean_no_cue"],
                                "passed": res["passed"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
