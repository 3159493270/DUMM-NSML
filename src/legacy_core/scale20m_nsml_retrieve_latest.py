# -*- coding: utf-8 -*-
"""Query->page/slot for the GLOBAL LATEST version of each key (last-write-wins).
Same nearest-key address + recency tie break + arc read head; not full NSML."""
import json, os, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_nsml_retrieve_latest_results.json")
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
            pages_cpu = model.nsml_pages[:count].detach().cpu()
            new_keys = pages_cpu[600:650, 0::2].reshape(-1).tolist()
            qkeys_list = sorted(set(new_keys))
            flat_keys = pages_cpu[:, 0::2].reshape(-1).tolist()
            flat_vals = pages_cpu[:, 1::2].reshape(-1).tolist()
            latest_idx = []; targets = []
            for q in qkeys_list:
                idxs = [i for i, k in enumerate(flat_keys) if k == q]
                j = max(idxs)
                latest_idx.append(j); targets.append(flat_vals[j])
            qkeys = torch.tensor(qkeys_list, dtype=torch.long, device=dev)
            tgt = torch.tensor(targets, dtype=torch.long, device=dev)
            pages = model.nsml_pages[:count].to(dev)
            allkeys = pages[:, 0::2]
            qemb = model.embed(qkeys)
            kemb = model.embed(allkeys).reshape(-1, model.d)
            scores = qemb @ kemb.t()
            scores = scores + torch.arange(scores.shape[1], device=dev).float().unsqueeze(0) * 1e-3
            idx = scores.argmax(-1)
            sel_page = idx // 4; sel_slot = idx % 4
            key_hit = allkeys.reshape(-1)[idx] == qkeys
            exact_latest = idx == torch.tensor(latest_idx, dtype=torch.long, device=dev)
            logits = model.archive_logits(pages[sel_page], sel_slot)
            val_hit = logits.argmax(-1) == tgt
        row = {"seed": seed, "count": count, "n_keys": len(qkeys_list),
               "key_hit": round(float(key_hit.float().mean()), 4),
               "exact_latest_idx": round(float(exact_latest.float().mean()), 4),
               "latest_value_hit": round(float(val_hit.float().mean()), 4),
               "run_ok": True}
        rows.append(row); print("SEED", row, flush=True)
    res = {"note": "Diagnostic only: query->page/slot for GLOBAL LATEST version of each key; nearest-key+recency tie+arc head; not full NSML/own library/assembly; no release",
           "rows": rows, "run_ok": all(r.get("run_ok") for r in rows and rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

