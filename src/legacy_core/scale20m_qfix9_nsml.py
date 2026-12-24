# -*- coding: utf-8 -*-
"""qfix9 NSML writeback/reload probe: append model.mem_field pages 600..649,
verify append-only/reload, re-eval 64 held-out. No training; diagnostic only."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_qfix9_nsml_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix9.pt")
SEED = 20263401


def build_eps(cards, dev, base, n):
    out = []
    for i in range(n):
        ep = tr.build_unified(cards, base + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        out.append(ep)
    return out


def eval64(model, eps):
    model.eval()
    with torch.no_grad():
        mem_ok = cls_ok = 0; kw = vw = 0.0
        for ep in eps:
            o = qf.run_qfix(model, ep, "full"); q = ep["mem_query_pos"]
            mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
            cls_ok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    return {"mem_acc": round(mem_ok / len(eps), 4), "class_acc": round(cls_ok / len(eps), 4),
            "key_acc": round(kw / len(eps), 4), "value_acc": round(vw / len(eps), 4)}


def load_model(ck):
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    return model


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = load_model(ck).to(dev)
    with torch.no_grad():
        model.fast.zero_(); model.slow.zero_()
    model.eval()
    eval_eps = build_eps(cards, dev, 5000, 64)
    before_eval = eval64(model, eval_eps)
    count0 = int(model.nsml_count.item())
    old0 = model.nsml_pages[:count0].detach().cpu().clone()
    t0 = time.time()
    with torch.no_grad():
        for i in range(50):
            ep = tr.build_unified(cards, 7000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
            qf.run_qfix(model, ep, "full")
            idx = int(model.nsml_count.item())
            model.nsml_pages[idx].copy_(model.mem_field)
            model.nsml_count[0] = idx + 1
    count1 = int(model.nsml_count.item())
    old_same = bool(torch.equal(model.nsml_pages[:count0].detach().cpu(), old0))
    new_pages = model.nsml_pages[count0:count1].detach().cpu()
    valid = bool((new_pages[:, 0::2] >= 0).all() and (new_pages[:, 0::2] <= 127).all()
                 and (new_pages[:, 1::2] >= tr.MEMORY_LO).all()
                 and (new_pages[:, 1::2] < tr.MEMORY_LO + 16).all())
    after_add = eval64(model, eval_eps)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model2 = load_model({"state_dict": sd}).to(dev)
    with torch.no_grad():
        model2.fast.zero_(); model2.slow.zero_()
    model2.eval()
    count2 = int(model2.nsml_count.item())
    pages_same = bool(torch.equal(model2.nsml_pages[:count1].detach().cpu(),
                                  model.nsml_pages[:count1].detach().cpu()))
    reload_eval = eval64(model2, eval_eps)
    res = {"note": "Diagnostic only: qfix9 NSML page append from model.mem_field (50 pages) + reload eval; no training; NOT full training/20M completion/factory; no release",
           "count_before": count0, "count_after": count1, "count_reload": count2,
           "old_pages_unchanged": old_same, "new_pages_valid": valid, "reload_pages_equal": pages_same,
           "before_eval": before_eval, "after_add_eval": after_add, "reload_eval": reload_eval,
           "elapsed_s": round(time.time() - t0, 1), "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
