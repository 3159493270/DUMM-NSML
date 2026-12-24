# -*- coding: utf-8 -*-
"""Query->page/slot nearest-key NSML address diagnostic (3 seeds).
Not a trained page selector / not full NSML; uses all archive pages keys + recency tie break
and existing arc_* read head. Diagnostic only; no training; no release."""
import json, os, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_nsml_retrieve_results.json")
SEEDS = [20263401, 20263402, 20263403]


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    rows = []
    for seed in SEEDS:
        p = os.path.join(HERE, f"scale20m_qfix_nsml_seed{seed}.pt")
        if not os.path.exists(p):
            rows.append({"seed": seed, "missing": True}); continue
        model = load_qvec(p).to(dev); model.eval()
        count = int(model.nsml_count.item())
        with torch.no_grad():
            pages = model.nsml_pages[:count].to(dev)
            qpages = pages[600:650]          # new pages 600..649
            qkeys = qpages[:, 0::2].reshape(-1)  # 200
            tgt = qpages[:, 1::2].reshape(-1)
            allkeys = pages[:, 0::2]         # [N,4]
            qemb = model.embed(qkeys)
            kemb = model.embed(allkeys).reshape(-1, model.d)  # [N*4,d]
            scores = qemb @ kemb.t()
            # recency tie break: prefer later page/slot on exact key ties
            scores = scores + torch.arange(scores.shape[1], device=dev).float().unsqueeze(0) * 1e-7
            idx = scores.argmax(-1)
            sel_page = idx // 4; sel_slot = idx % 4
            key_hit = allkeys.reshape(-1)[idx] == qkeys
            logits = model.archive_logits(pages[sel_page], sel_slot)
            val_hit = logits.argmax(-1) == tgt
            key_flat = allkeys.reshape(-1).detach().cpu().tolist()
            key_ok = sum(1 for k in qkeys.detach().cpu().tolist() if key_flat.count(k) == 1)
        row = {"seed": seed, "count": count, "n_queries": len(qkeys),
               "key_hit": round(float(key_hit.float().mean()), 4),
               "value_hit": round(float(val_hit.float().mean()), 4),
               "unique_query_keys": int(key_ok),
               "run_ok": True}
        rows.append(row)
        print("SEED", row, flush=True)
    res = {"note": "Diagnostic only: query->page/slot nearest-key address + existing arc read head; recency tie break; NOT trained page selector/full NSML/own library/assembly; no release",
           "rows": rows, "run_ok": all(r.get("run_ok") for r in rows and rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
