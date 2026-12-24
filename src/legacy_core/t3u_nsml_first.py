# -*- coding: utf-8 -*-
"""T3U-NSML-first: model-level first-utterance local NSML bootstrap contract.
New T3U starts empty (nsml_count=0, all -1); first training-mode forward writes
page0; second forward appends page1 without overwriting page0; state_dict reload
keeps pages/count. NOT trained performance / NOT full NSML dialogue.
"""
import json, os, random, torch
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3u_nsml_first_results.json")
SEEDS = [20263001, 20263002, 20263003]
T2_SEEDS = [20263011, 20263012, 20263013]


def main():
    cards = tr.load_v12_train_cards()
    vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs
    cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, _ = tr.train_seed(t2seed, 1000, 4, verbose=False)
        torch.manual_seed(seed); random.seed(seed)
        model = tr.T3U()
        model.key_head.weight.data.copy_(t2m.write_head.weight[:128].detach())
        model.key_head.bias.data.copy_(t2m.write_head.bias[:128].detach())
        model.value_head.weight.data.copy_(t2m.write_head.weight[tr.VAL_LO:tr.VAL_LO + tr.VAL_N].detach())
        model.value_head.bias.data.copy_(t2m.write_head.bias[tr.VAL_LO:tr.VAL_LO + tr.VAL_N].detach())
        pre_count = int(model.nsml_count.item())
        pre_all_minus1 = bool((model.nsml_pages == -1).all().item())
        ep1 = tr.build_unified(cards, seed % 200, "A", seed)
        model.train()
        out1 = model.run(ep1, control="full")
        c1 = int(model.nsml_count.item())
        p0 = model.nsml_pages[0].tolist()
        mem1 = model.mem_field.tolist()
        p0_valid = (all(0 <= x <= 127 for x in p0[0::2])
                    and all(tr.MEMORY_LO <= x < tr.MEMORY_LO + 16 for x in p0[1::2]))
        ep2 = tr.build_unified(cards, (seed + 1) % 200, "B", seed)
        out2 = model.run(ep2, control="full")
        c2 = int(model.nsml_count.item())
        p0_after = model.nsml_pages[0].tolist()
        p1 = model.nsml_pages[1].tolist()
        p1_valid = (all(0 <= x <= 127 for x in p1[0::2])
                    and all(tr.MEMORY_LO <= x < tr.MEMORY_LO + 16 for x in p1[1::2]))
        sd = model.state_dict()
        model2 = tr.T3U()
        model2.mem_field = model.mem_field.clone()
        model2.load_state_dict(sd)
        c2r = int(model2.nsml_count.item())
        p0r = model2.nsml_pages[0].tolist()
        p1r = model2.nsml_pages[1].tolist()
        checks = {
            "I1_born_empty": pre_count == 0 and pre_all_minus1,
            "I2_first_forward_writes_page0": c1 == 1,
            "I3_second_forward_appends_no_overwrite": c2 == 2 and p0_after == p0,
            "I4_page0_equals_mem_field_valid": p0 == mem1 and p0_valid and p1_valid,
            "I5_state_reload_pages": c2r == c2 and p0r == p0 and p1r == p1,
            "I6_state_has_pages": "nsml_pages" in sd and "nsml_count" in sd,
        }
        rows.append({"seed": seed, "pre_count": pre_count, "c1": c1, "c2": c2,
                     "page0": p0, "page1": p1, "checks": checks,
                     "passed": all(checks.values())})
        print("SEED", seed, "checks", checks, "page0", p0, flush=True)
    res = {"note": "T3U-NSML-first model-level bootstrap contract; NOT trained performance / NOT full NSML dialogue; no external NSML/RAG",
           "rows": rows, "passed": all(r["passed"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
