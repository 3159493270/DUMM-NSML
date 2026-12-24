# -*- coding: utf-8 -*-
"""Gated linear probe: freeze 20M+keyhead2, qvec attention, extract gated value
embedding for 256 train/64 eval episodes; train a CPU linear head 1280->525.
Diagnostic only; not full training/20M completion/factory."""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_gated_results.json")
SEED = 20263401
CKPT = os.path.join(HERE, "scale20m_dml_600.pt")
KEYHEAD = os.path.join(HERE, "scale20m_keyhead2.pt")


def extract(model, cards, dev, base, n, tag):
    X = []; y = []; alpha_ok = 0; t0 = time.time()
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
            ek = model.embed(ids2[ep["mem_key_positions"]])
            ev = model.embed(ids2[ep["mem_value_positions"]])
            alpha = torch.softmax((qvec.unsqueeze(0) @ ek.t()) / (model.d ** 0.5), dim=-1)
            gated = (alpha @ ev)[0]
            qkey = int(ep["input_ids"][qpos]); keys = [int(x) for x in ep["key_targets"]]
            true_slot = keys.index(qkey) if qkey in keys else -1
            alpha_ok += int(int(alpha.argmax(-1)) == true_slot)
            X.append(gated.detach().cpu()); y.append(int(ep["target_ids"][qpos]))
            if (i + 1) % 64 == 0:
                print(tag, i + 1, "/", n, "elapsed", round(time.time() - t0, 1), flush=True)
    X = torch.stack(X); y = torch.tensor(y, dtype=torch.long)
    return X, y, round(alpha_ok / max(1, n), 4)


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
    Xtr, ytr, alpha_tr = extract(model, cards, dev, 4000, 256, "train")
    Xev, yev, alpha_ev = extract(model, cards, dev, 5000, 64, "eval")
    head = nn.Linear(Xtr.shape[1], 525)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    losses = []
    for step in range(1, 301):
        idx = torch.randint(0, len(Xtr), (64,))
        out = head(Xtr[idx]); loss = F.cross_entropy(out, ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 100, 200, 300):
            print("STEP", step, "loss", round(losses[-1], 4), flush=True)
    with torch.no_grad():
        tr_acc = float((head(Xtr).argmax(-1) == ytr).float().mean())
        ev_acc = float((head(Xev).argmax(-1) == yev).float().mean())
    res = {"note": "Diagnostic only: gated value-embedding linear probe, 256 train/64 eval, CPU head 300 steps; NOT full training/20M completion/factory; no release",
           "n_train": len(Xtr), "n_eval": len(Xev), "feature_dim": int(Xtr.shape[1]),
           "alpha_slot_train": alpha_tr, "alpha_slot_eval": alpha_ev,
           "train_acc": round(tr_acc, 4), "eval_acc": round(ev_acc, 4),
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "elapsed_s": round(time.time() - t0, 1),
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
