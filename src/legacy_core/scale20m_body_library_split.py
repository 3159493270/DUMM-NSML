# -*- coding: utf-8 -*-
"""Body / 小家伙NSML(prototype page table) split and reattach test.
Body saves state_dict without nsml_pages/nsml_count; library comes from per-seed .npz.
Reload body -> attach library -> eval archive 600..649 + local 64. Diagnostic only."""
import json, os, torch
import numpy as np
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_body_library_split_results.json")
SEEDS = [20263401, 20263402, 20263403]


def move(ep, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}


def build_eps(cards, dev, base, n, seed):
    return [move(tr.build_unified(cards, base + i, "ABC"[i % 3], seed,
                                  modality=i % 4, cls=i % 4), dev) for i in range(n)]


def eval_local(model, eps):
    model.eval(); mem = cls = 0; kw = vw = 0.0
    with torch.no_grad():
        for ep in eps:
            o = model.run(ep, "full"); q = ep["mem_query_pos"]
            mem += int(o["mem_logits"].argmax(-1) == ep["target_ids"][q])
            cls += int(o["class_logits"].argmax(-1) == ep["target_ids"][-1])
            kw += float(o["key_acc"]); vw += float(o["value_acc"])
    n = len(eps)
    return {"mem_acc": round(mem / n, 4), "class_acc": round(cls / n, 4),
            "key_acc": round(kw / n, 4), "value_acc": round(vw / n, 4)}


def eval_archive(model, pages, dev):
    model.eval(); per = []; ok = total = 0
    with torch.no_grad():
        for s in range(4):
            logits = model.archive_logits(pages, torch.full((len(pages),), s, dtype=torch.long, device=dev))
            tgt = pages[:, 2 * s + 1]
            per.append(round(float((logits.argmax(-1) == tgt).float().mean()), 4))
            ok += int((logits.argmax(-1) == tgt).sum()); total += len(pages)
    return {"per_slot": per, "mean": round(ok / max(1, total), 4), "n_pages": len(pages)}


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed in SEEDS:
        src = os.path.join(HERE, f"scale20m_qfix_nsml_seed{seed}.pt")
        lib = os.path.join(HERE, f"scale20m_nsml_library_seed{seed}.npz")
        body = os.path.join(HERE, f"scale20m_body_seed{seed}.pt")
        ck = torch.load(src, map_location="cpu"); sd = ck["state_dict"]
        body_sd = {k: v for k, v in sd.items() if k not in ("nsml_pages", "nsml_count")}
        torch.save({"seed": seed, "state_dict": body_sd, "note": "body only; no nsml_pages/nsml_count"}, body)
        model = load_qvec(body).to(dev); model.eval()
        env_count0 = int(model.nsml_count.item())
        z = np.load(lib)
        pages = torch.from_numpy(z["pages"].astype(np.int64)).to(dev)
        count = int(z["count"][0])
        model.nsml_pages.copy_(pages)
        model.nsml_count[0] = count
        arch = eval_archive(model, model.nsml_pages[600:650], dev)
        local = eval_local(model, build_eps(cards, dev, 5000, 64, seed))
        row = {"seed": seed, "body_file": os.path.basename(body),
               "body_bytes": os.path.getsize(body), "body_has_pages": "nsml_pages" in body_sd,
               "body_has_count": "nsml_count" in body_sd,
               "count_before_attach": env_count0, "count_attached": int(model.nsml_count.item()),
               "pages_attached_exact": bool(torch.equal(model.nsml_pages.detach().cpu(),
                                                         torch.from_numpy(z["pages"].astype(np.int64)))),
               "archive_600_649": arch, "local": local, "run_ok": True}
        rows.append(row); print("SEED", row, flush=True)
    res = {"note": "Diagnostic only: body(no pages/count) + external 小家伙NSML prototype page library reattach; not full NSML/real interaction/assembly; no release",
           "rows": rows, "run_ok": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
