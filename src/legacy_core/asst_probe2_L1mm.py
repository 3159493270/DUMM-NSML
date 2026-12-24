# -*- coding: utf-8 -*-
"""asst_probe2_L1mm.py — 给“练了一晚上”的 L1MM 小家伙（v24 协议，v11 教材包）再摸一次底。
seed 20261221，按 v24 同协议重训并存权重，测：
  A. 教学前：probe 36 / dev 三模态 / text dev CE
  B. 教学后：probe 36 / dev 三模态 / fresh probe_v2 36
  C. 遗忘：dev 教学前 vs 教学后
输出：asst_probe2_L1mm_weights.pt / asst_probe2_L1mm_results.json
（toy 探测，非 AGI/大模型；不写论文）
"""
import json, os, random, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT
import asst_school_L1mm_v6 as V6
import asst_school_L1mm_v9 as V9
import asst_school_L1mm_v24 as V24

OUT_R = os.path.join(HERE, "asst_probe2_L1mm_results.json")
OUT_W = os.path.join(HERE, "asst_probe2_L1mm_weights.pt")
SEED = 20261221

def probe_acc(m, vocab, inv, probes, device):
    rows = []
    for c in probes:
        got, ok = V9.ask_card(m, V9.vocab, V9.inv, c, device)
        rows.append({"id": c["id"], "modality": c["modality"], "ok": bool(ok)})
    by = {}
    for r in rows:
        by.setdefault(r["modality"], [0, 0]); by[r["modality"]][1] += 1; by[r["modality"]][0] += int(r["ok"])
    return round(sum(r["ok"] for r in rows) / len(rows), 4), {k: round(v[0] / v[1], 3) for k, v in by.items()}

def dev_eval(m, vocab, inv, dev_by, device):
    dv = V6.label_eval(m, vocab, inv, [c for k in ("music", "image", "video") for c in dev_by[k]], device)
    dv_mean = round((dv["music"]["exact"] + dv["image"]["exact"] + dv["video"]["exact"]) / 3, 4)
    text_dev = V6.label_loss(m, vocab, dev_by["text"], device)
    return dv, dv_mean, text_dev

def main():
    music, image, video, text = V24.load_all()
    vocab, extras = V6.build_vocab(music, image, video, text); inv = {v: k for k, v in vocab.items()}
    V9.vocab = vocab; V9.inv = inv; V9.V = 512
    probes = json.load(open(os.path.join(V24.EXT, "probe_cards.json"), encoding="utf-8"))["cards"]
    fresh = json.load(open(os.path.join(ROOT, "教材", "扩展", "v10", "probe_cards_v2.json"), encoding="utf-8"))["cards"]
    all_cards = {"music": music, "image": image, "video": video, "text": text}
    train_by = {k: [c for c in v if c["split"] == "train"] for k, v in all_cards.items()}
    dev_by = {k: [c for c in v if c["split"] == "dev"] for k, v in all_cards.items()}
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    print("device", device, "probes", len(probes), "fresh", len(fresh), flush=True)
    torch.manual_seed(SEED); rng = random.Random(SEED)
    m = V24.make_model().to(device); opt = torch.optim.AdamW(m.parameters(), lr=V24.LR, weight_decay=V24.WD)
    t0 = time.time()
    bl = V9.train_base(m, opt, train_by, V24.BASE_STEPS, rng, device)
    print("base trained", bl, round(time.time() - t0, 1), flush=True)
    # A. before teach
    pre_probe, pre_probe_by = probe_acc(m, vocab, inv, probes, device)
    pre_dv, pre_dv_mean, pre_text = dev_eval(m, vocab, inv, dev_by, device)
    print("PRE probe", pre_probe, pre_probe_by, "dev", pre_dv_mean, "text", pre_text, flush=True)
    # B. teach exactly like v24
    corr = []; logs = []
    for r in range(2):
        log, corr, cl = V9.teach_round(m, opt, probes, corr, train_by, rng, device)
        logs.append({"round": r + 1, "first_ok": round(sum(x["first_ok"] for x in log) / len(log), 4),
                     "final_ok": round(sum(x["final_ok"] for x in log) / len(log), 4),
                     "corrections": sum(x["corrections"] for x in log)})
        print("round", logs[-1], round(time.time() - t0, 1), flush=True)
    fails = []
    for c in probes:
        got, ok = V9.ask_card(m, V9.vocab, V9.inv, c, device)
        if not ok: fails.append(c)
    tlog, corr, cl = V24.targeted_round(m, opt, fails, corr, train_by, rng, device)
    print("targeted", len(tlog), "fails", len(fails), round(time.time() - t0, 1), flush=True)
    # after teach
    post_probe, post_probe_by = probe_acc(m, vocab, inv, probes, device)
    post_dv, post_dv_mean, post_text = dev_eval(m, vocab, inv, dev_by, device)
    fresh_acc, fresh_by = probe_acc(m, vocab, inv, fresh, device)
    print("POST probe", post_probe, post_probe_by, "fresh", fresh_acc, fresh_by,
          "dev", post_dv_mean, "text", post_text, flush=True)
    res = {
        "note": "asst re-probe of L1MM (v24 protocol, v11 pack) seed 20261221: pre/post teach, fresh probe, forgetting check; toy; not paper",
        "seed": SEED, "params": sum(p.numel() for p in m.parameters()), "base_loss": bl,
        "pre": {"probe": pre_probe, "probe_by_mod": pre_probe_by, "dev": {k: pre_dv[k]["exact"] for k in ("music", "image", "video")},
                "dev_mean": pre_dv_mean, "text_dev_ce": pre_text},
        "teach": {"rounds": logs, "fails_after_2": len(fails), "fails_ids": [c["id"] for c in fails],
                  "targeted_corrections": sum(x["corrections"] for x in tlog)},
        "post": {"probe": post_probe, "probe_by_mod": post_probe_by,
                 "dev": {k: post_dv[k]["exact"] for k in ("music", "image", "video")}, "dev_mean": post_dv_mean,
                 "text_dev_ce": post_text, "fresh_probe": fresh_acc, "fresh_by_mod": fresh_by},
        "delta": {"probe": round(post_probe - pre_probe, 4), "dev_mean": round(post_dv_mean - pre_dv_mean, 4),
                  "text_dev_ce": round(post_text - pre_text, 4)},
        "elapsed_s": round(time.time() - t0, 1),
    }
    torch.save({"state_dict": m.state_dict(), "V": 512, "vocab": vocab, "seed": SEED,
                "note": "L1MM v24-protocol probe weights (after teach); toy"}, OUT_W)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False)[:1200], flush=True)

if __name__ == "__main__":
    main()
