# -*- coding: utf-8 -*-
"""gate2c_data.py: freeze/prepare the Gate 2c real textbook short-answer data.
No training; no edits to source data. Outputs stats + manifest under _coop.
Layout per W2 spec: key bytes + SEP(1) + answer bytes + EOS(260); V=261.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TUT = os.path.join(ROOT, "教材")
OUT_STATS = os.path.join(HERE, "gate2c_data_stats.json")
OUT_MANIFEST = os.path.join(HERE, "gate2c_manifest.json")

V = 261; SEP = 1; EOS = 260


def load_json(name):
    return json.load(open(os.path.join(TUT, name), encoding="utf-8"))


def text_tokens(s):
    return list(s.encode("utf-8"))


def main():
    train = load_json("qa_短答训练.json")["items"]
    para = load_json("qa_paraphrase_train.json")["items"]
    hold = load_json("qa_留出.json")["questions"]
    hold2 = load_json("qa_留出_v2.json")["questions"]
    fam = load_json("qa_家谱与来历.json")["questions"]

    kb = {x["id"]: x for x in train}
    assert len(kb) == 42, len(kb)
    # train query templates: 42 base + 52 variants
    base_q = [{"id": x["id"], "prompt": x["q"], "slot": x["id"], "answer": x["a"], "kind": "base"} for x in train]
    variants = []
    for it in para:
        if it.get("kind") != "variant":
            continue
        base_id = it["id"].rsplit("-v", 1)[0]
        assert base_id in kb, (it["id"], base_id)
        assert it["answer"] == kb[base_id]["a"], it["id"]
        variants.append({"id": it["id"], "prompt": it["prompt"], "slot": base_id,
                         "answer": it["answer"], "kind": "variant"})
    train_queries = base_q + variants
    assert len(base_q) == 42 and len(variants) == 52 and len(train_queries) == 94

    P17 = [x for x in hold if x["id"] != "hold-16"]
    R15 = [x for x in hold2 if x["id"] != "h2-02"]
    clean32 = P17 + R15
    excluded = {
        "hold-16": "must_contain=['赐名'] not covered by KB answers",
        "h2-02": "must_contain=['起名'] echo in question + typo in frozen answer",
    }
    # fam clean: drop questions whose prompt exactly matches a training base prompt
    train_prompts = {x["prompt"] for x in base_q}
    fam_clean = [x for x in fam if x["q"] not in train_prompts]

    # KB field (42 slots, variable length; no truncation/padding)
    field = []
    slot_spans = {}
    for x in train:
        start = len(field)
        k = text_tokens(x["q"])
        a = text_tokens(x["a"])
        field.extend(k); field.append(SEP); field.extend(a); field.append(EOS)
        slot_spans[x["id"]] = (start, len(field))
    assert len(field) == 2185, len(field)

    def query_record(x, split):
        return {"id": x["id"], "prompt": x.get("prompt", x.get("q")), "answer": x.get("a"), "split": split,
                "must_contain": x.get("must_contain")}

    # leakage guards: heldout prompts vs training prompts (exact)
    train_p = {x["prompt"] for x in train_queries}
    exact_overlap = {
        "P17_vs_train": sorted({x.get("prompt", x.get("q")) for x in P17} & train_p),
        "R15_vs_train": sorted({x.get("prompt", x.get("q")) for x in R15} & train_p),
        "fam_clean_vs_train": sorted({x["q"] for x in fam_clean} & train_p),
    }
    stats = {
        "note": "Gate 2c frozen data candidate (W2 spec); no training; source data untouched",
        "vocab": V, "sep": SEP, "eos": EOS,
        "counts": {"kb": len(kb), "train_queries": len(train_queries), "base": len(base_q),
                   "variants": len(variants), "P17": len(P17), "R15": len(R15),
                   "clean32": len(clean32), "fam_clean11": len(fam_clean),
                   "fam_total": len(fam), "excluded": excluded},
        "field_tokens": len(field),
        "kb_slot_spans": slot_spans,
        "ids": {"train_queries": [x["id"] for x in train_queries],
                "P17": [x["id"] for x in P17], "R15": [x["id"] for x in R15],
                "clean32": [x["id"] for x in clean32],
                "fam_clean": [x["id"] for x in fam_clean],
                "kb": [x["id"] for x in train]},
        "lengths": {
            "train_q_bytes_min_mean_max": [min(len(x["prompt"].encode()) for x in train_queries),
                                           round(sum(len(x["prompt"].encode()) for x in train_queries) / len(train_queries), 2),
                                           max(len(x["prompt"].encode()) for x in train_queries)],
            "answer_bytes_min_mean_max": [min(len(x["answer"].encode()) for x in train_queries),
                                          round(sum(len(x["answer"].encode()) for x in train_queries) / len(train_queries), 2),
                                          max(len(x["answer"].encode()) for x in train_queries)],
        },
        "exact_overlap": exact_overlap,
        "leakage_ok": all(len(v) == 0 for v in exact_overlap.values()),
    }
    open(OUT_STATS, "w", encoding="utf-8").write(json.dumps(stats, ensure_ascii=False, indent=1))
    manifest = {
        "note": "Gate 2c manifest (candidate; pre-registration not yet frozen; do not run as gate yet)",
        "kb": [{"id": x["id"], "q": x["q"], "a": x["a"]} for x in train],
        "train_queries": train_queries,
        "P17": [query_record(x, "P17") for x in P17],
        "R15": [query_record(x, "R15") for x in R15],
        "clean32": [query_record(x, "clean32") for x in clean32],
        "fam_clean": [query_record(x, "fam_clean") for x in fam_clean],
    }
    open(OUT_MANIFEST, "w", encoding="utf-8").write(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(json.dumps({"counts": stats["counts"], "field_tokens": stats["field_tokens"],
                      "leakage_ok": stats["leakage_ok"], "exact_overlap": exact_overlap,
                      "stats": OUT_STATS, "manifest": OUT_MANIFEST}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
