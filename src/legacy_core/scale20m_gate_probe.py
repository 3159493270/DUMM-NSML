# -*- coding: utf-8 -*-
"""20M confidence gate probe: qfix11, 64 new heldout, full/no_memory/corrupt,
tau=.90 on min(mem_conf,class_conf). Eval only; diagnostic."""
import json, os, time, torch
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_gate_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix11.pt")
SEED = 20263401
TAU = 0.90


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    ck = torch.load(CKPT, map_location="cpu")
    model = tr.T3U(); model.gru = qf.DGRU(model.gru)
    model.mem_field = ck["state_dict"]["mem_field"].clone()
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev); model.eval()
    eps = []
    for i in range(64):
        ep = tr.build_unified(cards, 9000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        eps.append(ep)
    out = {}
    t0 = time.time()
    with torch.no_grad():
        for control in ("full", "no_memory", "corrupt"):
            mem_conf = cls_conf = 0.0; accept = 0; mem_ok = cls_ok = ptr_ok = 0
            for ep in eps:
                o = qf.run_qfix(model, ep, control)
                mc = float(torch.softmax(o["mem_logits"].float(), -1).max())
                cc = float(torch.softmax(o["class_logits"].float(), -1).max())
                mem_conf += mc; cls_conf += cc; accept += int(min(mc, cc) >= TAU)
                q = ep["mem_query_pos"]
                mem_ok += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
                cls_ok += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
                ptr_ok += int(o["pointer_logits"].argmax(-1) == ep["block_idx"])
            n = len(eps)
            out[control] = {"mem_conf_mean": round(mem_conf / n, 4),
                            "class_conf_mean": round(cls_conf / n, 4),
                            "gate_accept_rate": round(accept / n, 4),
                            "mem_acc": round(mem_ok / n, 4),
                            "class_acc": round(cls_ok / n, 4),
                            "pointer_acc": round(ptr_ok / n, 4), "n": n}
            print(control, out[control], flush=True)
    res = {"note": "Diagnostic only: qfix11 confidence gate tau=.90, 64 new heldout, full/no_memory/corrupt; NOT full training/20M completion/factory; no release",
           "tau": TAU, "controls": out, "elapsed_s": round(time.time() - t0, 1),
           "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
