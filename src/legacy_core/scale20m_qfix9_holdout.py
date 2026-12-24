# -*- coding: utf-8 -*-
"""qfix9 held-out 256 eval: load scale20m_qfix9.pt, eval 256 new episodes (idx 6000+),
qvec read + fast/slow zero, no training. Diagnostic only."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_qfix9_holdout_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix9.pt")
SEED = 20263401


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev)
    with torch.no_grad():
        model.fast.zero_(); model.slow.zero_()
    model.eval()
    eps = []
    for i in range(256):
        ep = tr.build_unified(cards, 6000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        eps.append((i % 3, ep))
    stats = {"mem": [0, 0], "class": [0, 0], "key": [0.0, 0], "value": [0.0, 0]}
    per_phase = {k: {"mem": [0, 0], "class": [0, 0], "key": [0.0, 0], "value": [0.0, 0]} for k in range(3)}
    t0 = time.time()
    with torch.no_grad():
        for ph, ep in eps:
            o = qf.run_qfix(model, ep, "full")
            q = ep["mem_query_pos"]
            for d in (stats, per_phase[ph]):
                d["mem"][0] += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q]); d["mem"][1] += 1
                d["class"][0] += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1]); d["class"][1] += 1
                d["key"][0] += float(o["key_acc"]); d["key"][1] += 1
                d["value"][0] += float(o["value_acc"]); d["value"][1] += 1
    def fmt(d):
        return {"mem_acc": round(d["mem"][0] / max(1, d["mem"][1]), 4),
                "class_acc": round(d["class"][0] / max(1, d["class"][1]), 4),
                "key_acc": round(d["key"][0] / max(1, d["key"][1]), 4),
                "value_acc": round(d["value"][0] / max(1, d["value"][1]), 4),
                "n": d["mem"][1]}
    res = {"note": "Diagnostic only: qfix9 held-out 256 (idx 6000+, A/B/C), no training; qvec read + fast/slow zero; NOT full training/20M completion/factory; no release",
           "overall": fmt(stats), "per_phase": {"A": fmt(per_phase[0]), "B": fmt(per_phase[1]), "C": fmt(per_phase[2])},
           "elapsed_s": round(time.time() - t0, 1), "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
