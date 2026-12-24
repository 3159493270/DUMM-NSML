# -*- coding: utf-8 -*-
"""Head-fix probe: qvec attention selects slot => gated (value embedding) only into head;
freeze all except head; fixed 16 train / 8 eval; 100 steps lr=1e-4; diagnostic only."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_headfix_results.json")
SEED = 20263401
CKPT = os.path.join(HERE, "scale20m_dml_600.pt")
KEYHEAD = os.path.join(HERE, "scale20m_keyhead2.pt")


def run_gated(model, ep):
    ids = ep["input_ids"]; types = ep["type_ids"]; pos = ep["pos_ids"]
    cue_id = ids[-1]; tag_ids = ids[ep["block_tag_positions"]]
    h1 = model.backbone_h(ids, types, pos, type_zero=False)
    wp = ep["write_positions"]
    key_logits = model.key_head(h1[wp]); val_logits = model.value_head(h1[wp])
    key_pred = key_logits.argmax(-1); val_pred = val_logits.argmax(-1)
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
    mem_logits = model.head(gated.unsqueeze(0))
    tag_h = h2[ep["block_tag_positions"]]
    q = model.cue_proj(h2[-1]); k = model.tag_proj(tag_h)
    pointer_logits = (q @ k.t()) / (model.d ** 0.5)
    p = torch.softmax(pointer_logits, dim=-1)
    class_logits = model.class_head(p @ h2[ep["block_end_positions"]])
    return {"mem_logits": mem_logits, "class_logits": class_logits, "pointer_logits": pointer_logits,
            "key_acc": float((key_pred == ep["key_targets"]).float().mean()),
            "value_acc": float((val_pred == ep["value_targets"]).float().mean())}


def evaluate(model, eps):
    model.eval()
    with torch.no_grad():
        mem_ok = mem_tot = cls_ok = cls_tot = 0; kw = vw = 0.0
        for ep in eps:
            o = run_gated(model, ep); q = ep["mem_query_pos"]
            mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q]); mem_tot += 1
            cls_ok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1]); cls_tot += 1
            kw += o["key_acc"]; vw += o["value_acc"]
    return {"mem_acc": round(mem_ok / max(1, mem_tot), 4),
            "class_acc": round(cls_ok / max(1, cls_tot), 4),
            "key_acc": round(kw / max(1, len(eps)), 4),
            "value_acc": round(vw / max(1, len(eps)), 4)}


def make_eps(cards, dev, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "A", SEED, modality=i % 4, cls=i % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        out.append(ep)
    return out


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
    train_eps = make_eps(cards, dev, 4000, 16)
    eval_eps = make_eps(cards, dev, 3000, 8)
    before_train = evaluate(model, train_eps); before_eval = evaluate(model, eval_eps)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("head."))
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=1e-4)
    losses = []; logs = []; t_all = time.time()
    for step in range(1, 101):
        ep = train_eps[(step - 1) % len(train_eps)]
        o = run_gated(model, ep)
        loss = F.cross_entropy(o["mem_logits"], ep["target_ids"][ep["mem_query_pos"]].unsqueeze(0))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.item()))
        if step in (1, 25, 50, 75, 100):
            ev = evaluate(model, eval_eps); trn = evaluate(model, train_eps)
            logs.append({"step": step, "loss": round(losses[-1], 4), "eval": ev, "train": trn})
            print("STEP", step, "loss", round(losses[-1], 4), "eval_mem", ev["mem_acc"],
                  "train_mem", trn["mem_acc"], flush=True)
    res = {"note": "Diagnostic only: gated-only head, qvec attention + fast/slow zero, fixed 16 train/8 eval, head only lr=1e-4 100 steps; NOT full training/20M completion/factory; no release",
           "before_train": before_train, "before_eval": before_eval, "logs": logs,
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "total_s": round(time.time() - t_all, 1),
           "run_ok": bool(torch.isfinite(torch.tensor(losses)).all()),
           "passed": bool(torch.isfinite(torch.tensor(losses)).all())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
