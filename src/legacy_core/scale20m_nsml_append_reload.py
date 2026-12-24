# -*- coding: utf-8 -*-
"""Body + external 小家伙NSML prototype library: append 10 pages, save external
library, reload fresh body+library, eval archive/local. No training; diagnostic only."""
import json, os, torch
import numpy as np
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_nsml_append_reload_results.json")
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


def attach(model, lib_path, dev):
    z = np.load(lib_path)
    model.nsml_pages.copy_(torch.from_numpy(z["pages"].astype(np.int64)).to(dev))
    model.nsml_count[0] = int(z["count"][0])
    return int(z["count"][0])


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed in SEEDS:
        body = os.path.join(HERE, f"scale20m_body_seed{seed}.pt")
        lib = os.path.join(HERE, f"scale20m_nsml_library_seed{seed}.npz")
        newlib = os.path.join(HERE, f"scale20m_nsml_library_seed{seed}_after_append.npz")
        model = load_qvec(body).to(dev); model.eval()
        c0 = attach(model, lib, dev)
        old0 = model.nsml_pages[:c0].detach().cpu().clone()
        with torch.no_grad():
            for i in range(10):
                ep = move(tr.build_unified(cards, 7100 + i, "ABC"[i % 3], seed,
                                           modality=i % 4, cls=i % 4), dev)
                model.run(ep, "full", write_nsml=True)
        c1 = int(model.nsml_count.item())
        old_same = bool(torch.equal(model.nsml_pages[:c0].detach().cpu(), old0))
        pages = model.nsml_pages.detach().cpu().numpy().astype(np.int64)
        np.savez_compressed(newlib, pages=pages, count=np.array([c1], dtype=np.int64))
        arch_append = eval_archive(model, model.nsml_pages[c0:c1], dev)
        local_append = eval_local(model, build_eps(cards, dev, 5000, 64, seed))
        # fresh body + new external library
        m2 = load_qvec(body).to(dev); m2.eval()
        c2 = attach(m2, newlib, dev)
        pages_same = bool(torch.equal(m2.nsml_pages.detach().cpu(), torch.from_numpy(pages)))
        arch_reload = eval_archive(m2, m2.nsml_pages[c0:c1], dev)
        local_reload = eval_local(m2, build_eps(cards, dev, 5000, 64, seed))
        row = {"seed": seed, "count_before": c0, "count_after_append": c1,
               "count_after_reload": c2, "old_pages_unchanged": old_same,
               "reload_pages_exact": pages_same,
               "archive_650_659": arch_append, "archive_650_659_reload": arch_reload,
               "local_append": local_append, "local_reload": local_reload,
               "library_file": os.path.basename(newlib), "run_ok": True}
        rows.append(row); print("SEED", row, flush=True)
    res = {"note": "Diagnostic only: body + external 小家伙NSML prototype page library append10/save/reload; not full NSML/real interaction/assembly; no release",
           "rows": rows, "run_ok": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
