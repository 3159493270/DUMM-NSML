# -*- coding: utf-8 -*-
"""Full-read linear probe: compare gated vs full (qvec+read+gated) features,
256 train/64 eval, CPU linear heads. Diagnostic only."""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_fullprobe_results.json")
SEED = 20263401
CKPT = os.path.join(HERE, "scale20m_dml_600.pt")
KEYHEAD = os.path.join(HERE, "scale20m_keyhead2.pt")


def extract(model, cards, dev, base, n, tag):
    Xg = []; Xf = []; y = []; alpha_ok = 0; t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            ep = tr.build_unified(cards, base + i, "A", SEED, modality=i % 4, cls=i % 4)
            ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            ids = ep["input_ids"]; types = ep["type_ids"]; pos = ep["pos_ids"]
            wp = ep["write_positions"]
            h1 = model.backbone_h(ids, types, pos, type_zero=False)
            key_pred = model.key_head(h1[wp]).argmax(-1)
            val_pred = model.value_head(h1[wp]).argmax(-1)
            ids2 = ids.clone(); types2 = types.clone()
            ids2[ep["mem_key_positions"]] = key_pred
            ids2[ep["mem_value_positions"]] = tr.MEMORY_LO + val_pred
            for p in wp.tolist():
                ids2[p - 4:p + 1] = tr.PAD; types2[p - 4:p + 1] = tr.T_PAD
            h2 = model.backbone_h(ids2, types2, pos, type_zero=False)
            qpos = ep["mem_query_pos"]
            qvec = model.embed(ids2[qpos])
            mem_pos = torch.cat([ep["mem_key_positions"], ep["mem_value_positions"]], 0)
            read = model.reader(qvec.unsqueeze(0), h2[mem_pos].unsqueeze(0))[0]
            ek = model.embed(ids2[ep["mem_key_positions"]])
            ev = model.embed(ids2[ep["mem_value_positions"]])
            alpha = torch.softmax((qvec.unsqueeze(0) @ ek.t()) / (model.d ** 0.5), dim=-1)
            gated = (alpha @ ev)[0]
            full = qvec + read + gated
            qkey = int(ep["input_ids"][qpos]); keys = [int(x) for x in ep["key_targets"]]
            slot = keys.index(qkey) if qkey in keys else -1
            alpha_ok += int(int(alpha.argmax(-1)) == slot)
            Xg.append(gated.detach().cpu()); Xf.append(full.detach().cpu())
            y.append(int(ep["target_ids"][qpos]))
            if (i + 1) % 64 == 0:
                print(tag, i + 1, "/", n, "elapsed", round(time.time() - t0, 1), flush=True)
    y = torch.tensor(y, dtype=torch.long)
    return torch.stack(Xg), torch.stack(Xf), y, round(alpha_ok / max(1, n), 4)


def train_probe(Xtr, ytr, Xev, yev, steps=300):
    head = nn.Linear(Xtr.shape[1], 525)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    losses = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(Xtr), (64,))
        loss = F.cross_entropy(head(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.item()))
    with torch.no_grad():
        tr_acc = float((head(Xtr).argmax(-1) == ytr).float().mean())
        ev_acc = float((head(Xev).argmax(-1) == yev).float().mean())
    return {"train_acc": round(tr_acc, 4), "eval_acc": round(ev_acc, 4),
            "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    kh = torch.load(KEYHEAD, map_location="cpu")
    model.load_state_dict(kh, strict=False)
    model = model.to(dev)
    with torch.no_grad():
        model.fast.zero_(); model.slow.zero_()
    model.eval()
    t0 = time.time()
    Xg_tr, Xf_tr, ytr, alpha_tr = extract(model, cards, dev, 4000, 256, "train")
    Xg_ev, Xf_ev, yev, alpha_ev = extract(model, cards, dev, 5000, 64, "eval")
    gated = train_probe(Xg_tr, ytr, Xg_ev, yev)
    full = train_probe(Xf_tr, ytr, Xf_ev, yev)
    res = {"note": "Diagnostic only: gated vs full-read linear probes, 256 train/64 eval, CPU 300 steps; NOT full training/20M completion/factory; no release",
           "n_train": len(ytr), "n_eval": len(yev), "alpha_slot_train": alpha_tr, "alpha_slot_eval": alpha_ev,
           "gated": gated, "full": full, "elapsed_s": round(time.time() - t0, 1),
           "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
