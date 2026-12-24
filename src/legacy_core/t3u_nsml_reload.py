# -*- coding: utf-8 -*-
"""T3U unified toy: T2/T3a memory write+query AND T3c-SS cue-selected all-modal
class read in ONE 1-layer GRU car. Self-supervised tag pointer; no external
teacher; memory values are generated, not teacher-forced. 3 seeds x1500; toy;
NOT full T3/T4/T5/6.8M."""
import json, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_v5_facthidden_car import T3AFactHiddenCar
from t3a_v5_audio_formal import load_audio_cards
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import (load_v12_train_cards, TAG_TEXT, TAG_IMAGE, TAG_MUSIC, TAG_VIDEO, EOS,
    T_SPECIAL, T_TEXT_CONTEXT, T_IMAGE_CONTEXT, T_VIDEO_RESERVED, T_AUDIO_RESERVED,
    T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY, MW, MK, MV, MQ,
    MEMORY_LO, VALUE_POOL, PAD, T_PAD, TEXT_BLOCK_LEN, IMAGE_BLOCK_LEN, AUDIO_LO, VIDEO_LO)
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3u_nsml_reload_meta.json")
CKPT_DIR = os.path.join(HERE, "nsml_reload_ckpts")
SEEDS = [20262901, 20262902, 20262903]
T2_SEEDS = [20262911, 20262912, 20262913]
AUDIO_LEN = 16
VIDEO_BLOCK_LEN = 64
CUE_TAGS = [TAG_TEXT, TAG_IMAGE, TAG_VIDEO, TAG_MUSIC]


def build_unified(cards, idx, phase, seed, modality=None, cls=None, slots=4):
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
    blocks = [
        (TAG_TEXT, tb, T_TEXT_CONTEXT),
        (TAG_IMAGE, [261 + t for t in it], T_IMAGE_CONTEXT),
        (TAG_VIDEO, [VIDEO_LO + t for t in vt], T_VIDEO_RESERVED),
        (TAG_MUSIC, [AUDIO_LO + t for t in at], T_AUDIO_RESERVED),
    ]
    order = list(range(4)); rng.shuffle(order)
    ids, types, block_end_positions, block_tag_positions = [], [], [], []
    for i in order:
        tag, data, typ = blocks[i]
        block_tag_positions.append(len(ids))
        ids.append(tag); types.append(T_SPECIAL)
        ids += data; types += [typ] * len(data)
        block_end_positions.append(len(ids) - 1)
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
    # memory query (before cue); target value token at the qkey position itself
    q_idx = rng.randrange(slots)
    ids += [MQ, keys[q_idx]]
    types += [T_MEMORY_QUERY, T_MEMORY_QUERY]
    mem_query_pos = len(ids) - 1
    # cue for modality selection; class target at last token
    ids.append(MQ); types.append(T_MEMORY_QUERY)
    ids.append(CUE_TAGS[mod]); types.append(T_MEMORY_QUERY)
    target_ids = [-100] * len(ids); loss_mask = [False] * len(ids)
    target_ids[mem_query_pos] = vals[q_idx]; loss_mask[mem_query_pos] = True
    target_ids[-1] = c; loss_mask[-1] = True
    return {"phase": phase, "idx": idx, "input_ids": torch.tensor(ids, dtype=torch.long),
            "type_ids": torch.tensor(types, dtype=torch.long), "pos_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool), "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "write_positions": torch.tensor(write_pos, dtype=torch.long),
            "mem_key_positions": torch.tensor(mem_key_pos, dtype=torch.long),
            "mem_value_positions": torch.tensor(mem_val_pos, dtype=torch.long),
            "key_targets": torch.tensor(key_tg, dtype=torch.long), "value_targets": torch.tensor(val_tg, dtype=torch.long),
            "block_end_positions": torch.tensor(block_end_positions, dtype=torch.long),
            "block_tag_positions": torch.tensor(block_tag_positions, dtype=torch.long),
            "mem_query_pos": mem_query_pos,
            "modality": mod, "class": c, "block_idx": order.index(mod)}


class T3U(T3AFactHiddenCar):
    def __init__(self):
        super().__init__()
        self.cue_proj = nn.Linear(self.d, self.d)
        self.tag_proj = nn.Linear(self.d, self.d)
        self.class_head = nn.Linear(self.d, 4)
        # local native NSML store: one 8-token page (4 key+4 value) per training step;
        # append-only in this toy, never overwrite; persisted in state_dict.
        self.register_buffer("nsml_pages", torch.full((8000, 8), -1, dtype=torch.long))
        self.register_buffer("nsml_count", torch.zeros(1, dtype=torch.long))
        # neural archive read head (trained after base T3U, base frozen)
        self.arc_q = nn.Linear(self.d, self.d)
        self.arc_slot = nn.Embedding(4, self.d)
        self.arc_head = nn.Linear(self.d, self.head.out_features)

    def archive_logits(self, pages, slots):
        """pages: [B,8] (4 key + 4 value); slots: [B] node slot in 0..3.
        node-ID disambiguation: slot embeddings added to key context and query."""
        B = pages.shape[0]
        keys = self.embed(pages[:, 0::2]) + self.arc_slot.weight.unsqueeze(0)  # [B,4,d]
        vals = self.embed(pages[:, 1::2])              # [B,4,d]
        qk = pages[torch.arange(B), 2 * slots]         # [B]
        q = self.arc_q(self.embed(qk)) + self.arc_slot(slots)  # [B,d]
        alpha = torch.softmax((q.unsqueeze(1) @ keys.transpose(1, 2)) / (self.d ** 0.5), dim=-1)
        gated = (alpha @ vals).squeeze(1)              # [B,d]
        return self.arc_head(q + gated)

    def run(self, ep, control="full"):
        ids = ep["input_ids"].clone(); types = ep["type_ids"].clone(); pos = ep["pos_ids"].clone()
        # self-supervised pointer target from input tag match
        cue_id = ids[-1]
        tag_ids = ids[ep["block_tag_positions"]]
        pidx = (tag_ids == cue_id).float().argmax()
        h1 = self.backbone_h(ids, types, pos, type_zero=False)
        wp = ep["write_positions"]
        key_logits = self.key_head(h1[wp]); val_logits = self.value_head(h1[wp])
        key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
        ids2 = ids.clone(); types2 = types.clone()
        ids2[ep["mem_key_positions"]] = key_pred
        ids2[ep["mem_value_positions"]] = MEMORY_LO + val_pred
        self.mem_field = torch.stack([key_pred, MEMORY_LO + val_pred], dim=1).flatten().detach()
        if self.training:
            idx = int(self.nsml_count.item())
            if idx < self.nsml_pages.shape[0]:
                self.nsml_pages[idx].copy_(self.mem_field)
                self.nsml_count[0] = idx + 1
        # hide fact blocks in the query pass
        for p in wp.tolist():
            ids2[p - 4:p + 1] = PAD
            types2[p - 4:p + 1] = T_PAD
        if control == "no_memory":
            ids2[ep["mem_key_positions"]] = PAD
            ids2[ep["mem_value_positions"]] = PAD
        elif control == "corrupt":
            idx = ep["mem_value_positions"]
            ids2[idx] = torch.roll(ids2[idx].clone(), 1)
        h2 = self.backbone_h(ids2, types2, pos, type_zero=False)
        mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0)
        # ---- memory query read at mem_query_pos ----
        qpos = ep["mem_query_pos"]
        qmem = h2[qpos]
        read = self.reader(qmem.unsqueeze(0), h2[mem_pos].unsqueeze(0))[0]
        ek = self.embed(ids2[ep["mem_key_positions"]]); ev = self.embed(ids2[ep["mem_value_positions"]])
        alpha = torch.softmax((qmem.unsqueeze(0) @ ek.t()) / (self.d ** 0.5), dim=-1)
        gated = (alpha @ ev)[0]
        Fm = ev.t() @ ek
        if self.training:
            with torch.no_grad():
                self.fast.mul_(0.95).add_(0.05 * Fm / (Fm.norm() + 1e-6))
        mem_last = qmem + read + gated + qmem @ self.fast + qmem @ self.slow
        mem_logits = self.head(mem_last.unsqueeze(0))
        # ---- cue pointer / class read at final cue ----
        tag_h = h2[ep["block_tag_positions"]]
        q = self.cue_proj(h2[-1]); k = self.tag_proj(tag_h)
        pointer_logits = (q @ k.t()) / (self.d ** 0.5)
        p = torch.softmax(pointer_logits, dim=-1)
        block_feat = p @ h2[ep["block_end_positions"]]
        class_logits = self.class_head(block_feat)
        key_loss = F.cross_entropy(key_logits, ep["key_targets"])
        val_loss = F.cross_entropy(val_logits, ep["value_targets"])
        mem_loss = F.cross_entropy(mem_logits, ep["target_ids"][qpos].unsqueeze(0))
        class_loss = F.cross_entropy(class_logits.unsqueeze(0), ep["target_ids"][-1:])
        return {"class_logits": class_logits, "mem_logits": mem_logits, "pointer_logits": pointer_logits,
                "pidx": pidx, "class_loss": class_loss, "mem_loss": mem_loss,
                "key_loss": key_loss, "value_loss": val_loss,
                "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
                "value_acc": float((val_pred == ep["value_targets"]).float().mean())}


def eval_all(model, cards, seed, phase, mode="full", n_per=8):
    model.eval(); class_acc = {}; pok = 0; ptotal = 0; mem_ok = 0; mem_total = 0; kw = vw = 0.0; total_n = 0
    with torch.no_grad():
        for mod in range(4):
            cok = 0; ctotal = 0
            for i in range(n_per):
                c = i % 4
                ep = build_unified(cards, 3000 + i, phase, seed, modality=mod, cls=c)
                if mode == "wrong_cue":
                    ep["input_ids"][-1] = CUE_TAGS[(mod + 1) % 4]
                out = model.run(ep, control=("full" if mode in ("full", "wrong_cue") else mode))
                cok += int(out["class_logits"].argmax(-1) == ep["target_ids"][-1]); ctotal += 1
                pok += int(out["pointer_logits"].argmax(-1) == ep["block_idx"]); ptotal += 1
                qpos = ep["mem_query_pos"]
                mem_ok += int(out["mem_logits"].argmax(-1) == ep["target_ids"][qpos]); mem_total += 1
                kw += float(out["key_acc"]); vw += float(out["value_acc"]); total_n += 1
            class_acc[mod] = round(cok / max(1, ctotal), 4)
    return class_acc, round(pok / max(1, ptotal), 4), round(mem_ok / max(1, mem_total), 4), round(kw / max(1, total_n), 4), round(vw / max(1, total_n), 4)


def eval_archive(model, lo=1200, hi=1500):
    model.eval(); out = {}
    with torch.no_grad():
        ids = torch.arange(lo, hi)
        pages = model.nsml_pages[ids]
        accs = []
        for s in range(4):
            logits = model.archive_logits(pages, torch.full((len(ids),), s, dtype=torch.long))
            acc = float((logits.argmax(-1) == pages[:, 2 * s + 1]).float().mean())
            out["slot%d" % s] = round(acc, 4); accs.append(acc)
        out["mean"] = round(sum(accs) / 4, 4)
        p0 = model.nsml_pages[0].unsqueeze(0).expand(4, -1)
        l0 = model.archive_logits(p0, torch.arange(4))
        out["page0_mean"] = round(float((l0.argmax(-1) == model.nsml_pages[0][1::2]).float().mean()), 4)
    return out


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = load_audio_cards()
    res = {"note": "T3U-NSML-reload: same R2 training (node-ID archive read head + local nsml_pages), saves per-seed local torch ckpt for fresh-process reload; fresh seeds 20262901-03 (T2 seeds 20262911-13); toy; NOT full T3/NSML dialogue/6.8M",
           "video_cards_sha256": vsha, "runs": []}
    os.makedirs(CKPT_DIR, exist_ok=True)
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3U()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_unified(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep, control="full")
            loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                    + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        # local native NSML store shell: one page per training step; check append-only + state_dict reload
        nsml_count = int(model.nsml_count.item())
        page0 = model.nsml_pages[0].tolist()
        last_page = model.nsml_pages[nsml_count - 1].tolist() if nsml_count > 0 else []
        page_valid = (bool(page0) and all(0 <= int(v) <= 127 for v in page0[0::2])
                      and all(MEMORY_LO <= int(v) < MEMORY_LO + 16 for v in page0[1::2])
                      and all(MEMORY_LO <= int(v) < MEMORY_LO + 16 for v in last_page[1::2]))
        sd = model.state_dict()
        model2 = T3U()
        model2.mem_field = model.mem_field.clone()
        model2.load_state_dict(sd)
        reload_count = int(model2.nsml_count.item())
        reload_page0 = model2.nsml_pages[0].tolist()
        reload_last = model2.nsml_pages[reload_count - 1].tolist() if reload_count > 0 else []
        store_reload_equal = (reload_count == nsml_count and reload_page0 == page0 and reload_last == last_page)
        state_has_nsml = "nsml_pages" in sd and "nsml_count" in sd
        store_ok = (nsml_count == 1500 and page_valid and store_reload_equal and state_has_nsml)
        # ---- neural archive read head: freeze base, train arc_q/arc_head on pages 0..1199 ----
        base_sd = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("arc_")}
        for n, p in model.named_parameters():
            if not n.startswith("arc_"):
                p.requires_grad_(False)
        arc_params = [p for n, p in model.named_parameters() if n.startswith("arc_")]
        opt_arc = torch.optim.Adam(arc_params, lr=1e-3)
        torch.manual_seed(seed + 777)
        for astep in range(1, 301):
            pidx = torch.randint(0, 1200, (64,))
            slots = torch.randint(0, 4, (64,))
            pages = model.nsml_pages[pidx]
            logits = model.archive_logits(pages, slots)
            targets = pages[torch.arange(64), 2 * slots + 1]
            loss = F.cross_entropy(logits, targets)
            opt_arc.zero_grad(); loss.backward(); opt_arc.step()
        base_unchanged = all(torch.equal(p.detach(), base_sd[k])
                             for k, p in model.state_dict().items() if k in base_sd)
        arch = eval_archive(model)
        sd_arc = model.state_dict()
        model3 = T3U(); model3.mem_field = model.mem_field.clone(); model3.load_state_dict(sd_arc)
        arch_reload = eval_archive(model3)
        archive_state_has = ("arc_q.weight" in sd_arc and "arc_slot.weight" in sd_arc
                             and "arc_head.weight" in sd_arc)
        archive_ok = (arch["mean"] >= 0.90 and arch["page0_mean"] == 1.0
                      and arch_reload["mean"] == arch["mean"] and arch_reload["page0_mean"] == arch["page0_mean"]
                      and base_unchanged and archive_state_has)
        full = {ph: eval_all(model, cards, seed, ph, "full", 8) for ph in ("A", "B", "C")}
        nomem = {ph: eval_all(model, cards, seed, ph, "no_memory", 8) for ph in ("A", "B", "C")}
        corrupt = {ph: eval_all(model, cards, seed, ph, "corrupt", 8) for ph in ("A", "B", "C")}
        wrong = {ph: eval_all(model, cards, seed, ph, "wrong_cue", 8) for ph in ("A", "B", "C")}
        row = {"seed": seed, "t2_seed": t2seed,
               "class_full": {ph: full[ph][0] for ph in full},
               "class_wrong_cue": {ph: wrong[ph][0] for ph in wrong},
               "pointer_acc": {ph: full[ph][1] for ph in full},
               "pointer_acc_wrong_cue": {ph: wrong[ph][1] for ph in wrong},
               "mem_full": {ph: full[ph][2] for ph in full},
               "mem_no_memory": {ph: nomem[ph][2] for ph in nomem},
               "mem_corrupt": {ph: corrupt[ph][2] for ph in corrupt},
               "write_acc": {ph: [full[ph][3], full[ph][4]] for ph in full},
               "params": sum(p.numel() for p in model.parameters()),
               "state_has_fast_slow": "fast" in model.state_dict() and "slow" in model.state_dict(),
               "nsml_count": nsml_count, "nsml_page0": page0, "nsml_last_page": last_page,
               "nsml_page_valid": page_valid, "nsml_store_reload_equal": store_reload_equal,
               "nsml_state_has_pages": "nsml_pages" in sd and "nsml_count" in sd,
               "store_ok": store_ok,
               "archive": arch, "archive_reload": arch_reload,
               "archive_state_has": archive_state_has, "archive_base_unchanged": base_unchanged,
               "archive_ok": archive_ok}
        ckpt_path = os.path.join(CKPT_DIR, "seed_%d.pt" % seed)
        torch.save({"seed": seed, "t2_seed": t2seed, "state_dict": model.state_dict()}, ckpt_path)
        row["checkpoint"] = os.path.basename(ckpt_path)
        row["checkpoint_bytes"] = os.path.getsize(ckpt_path)
        res["runs"].append(row)
        print("SEED", seed, "class", row["class_full"], "ptr", row["pointer_acc"], "mem", row["mem_full"],
              "mem_nomem", row["mem_no_memory"], "mem_corrupt", row["mem_corrupt"], "wrong", row["class_wrong_cue"],
              "archive", arch["mean"], "archive_ok", archive_ok, flush=True)
    for key in ("class_full", "class_wrong_cue", "mem_full", "mem_no_memory", "mem_corrupt"):
        res["mean_" + key] = {ph: {m: round(sum(r[key][ph][m] for r in res["runs"]) / len(res["runs"]), 4)
                                    for m in range(4)} for ph in ("A", "B", "C")} \
            if key.startswith("class_") else {ph: round(sum(r[key][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    for key in ("pointer_acc", "pointer_acc_wrong_cue"):
        res["mean_" + key] = {ph: round(sum(r[key][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["passed_t3u"] = (all(all(v >= 0.70 for v in res["runs"][i]["class_full"][ph].values()) for i in range(len(res["runs"])) for ph in ("A", "B", "C"))
                         and all(res["runs"][i]["pointer_acc"][ph] >= 0.90 for i in range(len(res["runs"])) for ph in ("A", "B", "C"))
                         and all(res["runs"][i]["mem_full"][ph] >= 0.70 for i in range(len(res["runs"])) for ph in ("A", "B", "C"))
                         and all(res["runs"][i]["mem_no_memory"][ph] <= 0.40 for i in range(len(res["runs"])) for ph in ("A", "B", "C"))
                         and all(res["runs"][i]["mem_corrupt"][ph] <= 0.40 for i in range(len(res["runs"])) for ph in ("A", "B", "C"))
                         and all(all(v <= 0.25 for v in res["runs"][i]["class_wrong_cue"][ph].values()) for i in range(len(res["runs"])) for ph in ("A", "B", "C")))
    res["passed_store"] = all(r["store_ok"] for r in res["runs"])
    res["passed_archive"] = all(r["archive_ok"] for r in res["runs"])
    res["passed"] = res["passed_t3u"] and res["passed_store"] and res["passed_archive"]
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"class_full": res["mean_class_full"], "mem_full": res["mean_mem_full"],
                                "mem_no_memory": res["mean_mem_no_memory"], "mem_corrupt": res["mean_mem_corrupt"],
                                "class_wrong_cue": res["mean_class_wrong_cue"],
                                "pointer_acc": res["mean_pointer_acc"],
                                "passed": res["passed"], "passed_t3u": res["passed_t3u"],
                                "passed_store": res["passed_store"], "passed_archive": res["passed_archive"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
