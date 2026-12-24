# -*- coding: utf-8 -*-
"""V5 toy car correction/version-retention contract (toy, local ckpts, no training).
Copies page0 -> corrected page with one value changed -> appends as page1500; old
page0 retained; neural archive read head reads old/new by page+slot; state reload.
"""
import json, os, torch
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v5_toy_car_correction_results.json")
SEEDS = [20262901, 20262902, 20262903]
CKPT_DIR = os.path.join(HERE, "nsml_reload_ckpts")


def read_slot(model, page_idx, slot):
    logits = model.archive_logits(model.nsml_pages[page_idx:page_idx + 1].clone(),
                                  torch.tensor([slot], dtype=torch.long))
    return int(logits.argmax(-1))


def main():
    rows = []
    for seed in SEEDS:
        ckpt_path = os.path.join(CKPT_DIR, "seed_%d.pt" % seed)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt["state_dict"]
        model = tr.T3U()
        model.mem_field = torch.zeros_like(state["mem_field"])
        model.load_state_dict(state)
        model.eval()
        pre_count = int(model.nsml_count.item())
        page0 = model.nsml_pages[0].tolist()
        old_vals = page0[1::2]
        old_slot0 = int(page0[1])
        new_slot0 = int(tr.MEMORY_LO + ((old_slot0 - tr.MEMORY_LO + 1) % 16))
        corrected = page0.copy()
        corrected[1] = new_slot0
        with torch.no_grad():
            old_before = [read_slot(model, 0, s) for s in range(4)]
            arch_before = tr.eval_archive(model)
            # append corrected as a new page; old page0 untouched
            model.nsml_pages[pre_count].copy_(torch.tensor(corrected, dtype=torch.long))
            model.nsml_count[0] = pre_count + 1
            old_after = [read_slot(model, 0, s) for s in range(4)]
            new_reads = [read_slot(model, pre_count, s) for s in range(4)]
            arch_after = tr.eval_archive(model)
        page0_after = model.nsml_pages[0].tolist()
        corrected_after = model.nsml_pages[pre_count].tolist()
        # score
        expected_old = old_vals
        expected_new = [new_slot0] + old_vals[1:]
        checks = {
            "I1_old_page_read_before": (old_before == expected_old
                                        and arch_before["mean"] == 1.0
                                        and arch_before["page0_mean"] == 1.0),
            "I2_append_corrected_no_overwrite": (int(model.nsml_count.item()) == pre_count + 1
                                                 and page0_after == page0
                                                 and corrected_after == corrected
                                                 and old_vals[1:] == old_vals[1:]),
            "I3_read_head_old_new": (old_after == expected_old and new_reads == expected_new),
            "I4_archive_old_kept": (arch_after["mean"] == 1.0 and arch_after["page0_mean"] == 1.0),
        }
        # state reload
        sd = model.state_dict()
        model2 = tr.T3U()
        model2.mem_field = model.mem_field.clone()
        model2.load_state_dict(sd)
        model2.eval()
        with torch.no_grad():
            old_r = [read_slot(model2, 0, s) for s in range(4)]
            new_r = [read_slot(model2, pre_count, s) for s in range(4)]
            arch_r = tr.eval_archive(model2)
        checks["I5_state_reload"] = (
            int(model2.nsml_count.item()) == pre_count + 1
            and model2.nsml_pages[0].tolist() == page0
            and model2.nsml_pages[pre_count].tolist() == corrected
            and old_r == expected_old and new_r == expected_new
            and arch_r["mean"] == 1.0 and arch_r["page0_mean"] == 1.0
            and all(k in sd for k in ("nsml_pages", "nsml_count",
                                      "arc_q.weight", "arc_slot.weight", "arc_head.weight")))
        passed = all(checks.values())
        rows.append({"seed": seed, "pre_count": pre_count, "old_slot0": old_slot0,
                     "new_slot0": new_slot0, "old_before": old_before, "old_after": old_after,
                     "new_reads": new_reads, "arch_before": arch_before, "arch_after": arch_after,
                     "checks": checks, "passed": passed})
        print("SEED", seed, "old", old_slot0, "new", new_slot0, "old_reads", old_after,
              "new_reads", new_reads, "passed", passed, flush=True)
    res = {"note": "V5 toy car correction/version-retention: old page0 kept, corrected page appended, neural read head reads old/new by page+slot; local ckpts; toy; NOT full T2/T3/NSML/6.8M",
           "rows": rows, "passed": all(r["passed"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"],
                                "rows": [{k: r[k] for k in ("seed", "old_slot0", "new_slot0", "passed")} for r in rows]},
                               ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
