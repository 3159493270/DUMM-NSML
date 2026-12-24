# -*- coding: utf-8 -*-
"""V5 toy car confidence-gated writeback contract (toy, local ckpts, no training).
Loads T3U-NSML-R2 ckpt; low-confidence no_memory episode must NOT write;
high-confidence full episode (class & mem softmax max >= tau=.90) appends page.
NOT a correctness verifier / NOT full v5/6.8M.
"""
import json, os, torch
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v5_toy_car_gate_results.json")
SEEDS = [20262901, 20262902, 20262903]
CKPT_DIR = os.path.join(HERE, "nsml_reload_ckpts")
TAU = 0.90


def conf(out):
    mem = float(torch.softmax(out["mem_logits"], -1).max())
    cls = float(torch.softmax(out["class_logits"], -1).max())
    return mem, cls, min(mem, cls)


def main():
    cards = tr.load_v12_train_cards()
    vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs
    cards["audio_cards"] = tr.load_audio_cards()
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
        ep = tr.build_unified(cards, seed % 200, "A", seed, modality=0, cls=0)
        # low-confidence control: no_memory must not write
        out_lo = model.run(ep, control="no_memory")
        lo_mem, lo_cls, lo_min = conf(out_lo)
        accept_lo = lo_min >= TAU
        count_after_lo = int(model.nsml_count.item())
        # high-confidence full: must write
        out_hi = model.run(ep, control="full")
        hi_mem, hi_cls, hi_min = conf(out_hi)
        accept_hi = hi_min >= TAU
        mem_target = int(ep["target_ids"][ep["mem_query_pos"]])
        cls_target = int(ep["target_ids"][-1])
        hi_ok = (int(out_hi["mem_logits"].argmax(-1)) == mem_target
                 and int(out_hi["class_logits"].argmax(-1)) == cls_target)
        if accept_hi:
            idx = int(model.nsml_count.item())
            model.nsml_pages[idx].copy_(model.mem_field)
            model.nsml_count[0] = idx + 1
        count_after_hi = int(model.nsml_count.item())
        new_page = model.nsml_pages[pre_count].tolist()
        mem_field = model.mem_field.tolist()
        page_ok = (new_page == mem_field
                   and all(0 <= x <= 127 for x in new_page[0::2])
                   and all(tr.MEMORY_LO <= x < tr.MEMORY_LO + 16 for x in new_page[1::2]))
        page0_unchanged = model.nsml_pages[0].tolist() == page0
        arch = tr.eval_archive(model)
        sd = model.state_dict()
        model2 = tr.T3U()
        model2.mem_field = model.mem_field.clone()
        model2.load_state_dict(sd)
        count_r = int(model2.nsml_count.item())
        arch_r = tr.eval_archive(model2)
        checks = {
            "I1_low_conf_no_write": (lo_min < TAU and not accept_lo
                                      and count_after_lo == pre_count and page0_unchanged),
            "I2_high_conf_write": (hi_min >= TAU and accept_hi and hi_ok
                                   and count_after_hi == pre_count + 1
                                   and page_ok and page0_unchanged),
            "I3_archive_after_write": (arch["mean"] == 1.0 and arch["page0_mean"] == 1.0),
            "I4_state_reload": (count_r == count_after_hi
                                and model2.nsml_pages[pre_count].tolist() == new_page
                                and model2.nsml_pages[0].tolist() == page0
                                and arch_r["mean"] == 1.0 and arch_r["page0_mean"] == 1.0
                                and all(k in sd for k in ("nsml_pages", "nsml_count",
                                                          "arc_q.weight", "arc_slot.weight", "arc_head.weight"))),
        }
        row = {"seed": seed, "pre_count": pre_count,
               "lo_mem_conf": round(lo_mem, 4), "lo_class_conf": round(lo_cls, 4),
               "lo_accept": accept_lo, "count_after_lo": count_after_lo,
               "hi_mem_conf": round(hi_mem, 4), "hi_class_conf": round(hi_cls, 4),
               "hi_accept": accept_hi, "count_after_hi": count_after_hi,
               "hi_correct": hi_ok, "page1501": new_page, "page0_unchanged": page0_unchanged,
               "archive": arch, "checks": checks, "passed": all(checks.values())}
        rows.append(row)
        print("SEED", seed, "lo", round(lo_min, 4), "accept_lo", accept_lo,
              "hi", round(hi_min, 4), "accept_hi", accept_hi,
              "count", count_after_hi, "passed", row["passed"], flush=True)
    res = {"note": "V5 toy car confidence-gated writeback contract; tau=.90; toy local ckpts; no training; not a correctness verifier / not full v5",
           "rows": rows, "passed": all(r["passed"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"],
                                "rows": [{k: r[k] for k in ("seed", "lo_mem_conf", "hi_mem_conf", "count_after_hi", "passed")} for r in rows]},
                               ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
