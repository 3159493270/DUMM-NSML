# -*- coding: utf-8 -*-
"""NSML-A5 unique node ID / key-collision contract (library-level, NOT neural).
T3U-NSML-R page0 showed key is not a unique node ID. This test verifies:
same-key versions retained, exact node-ID recall, key lookup = latest/history,
and page0 duplicate-key values are still individually resolvable by node ID.
"""
import json, os
from nsml_archive_contract import NSMLArchive

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "nsml_node_id_results.json")


def main():
    a = NSMLArchive(capacity=8)
    k_ids = [a.write("k", v, "dup-key") for v in ("v1", "v2", "v3")]
    k_hist = a.history("k")
    page_keys = [49, 12, 54, 54]
    page_vals = [461, 464, 461, 453]
    p_ids = [a.write(k, v, "page0-dup-key") for k, v in zip(page_keys, page_vals)]
    p54_hist = a.history(54)
    # state roundtrip via JSON
    raw = json.dumps(a.state_dict(), ensure_ascii=False)
    b = NSMLArchive(); b.load_state_dict(json.loads(raw))
    checks = {
        "I1_same_key_versions_retained": (len(k_ids) == 3 and len(set(k_ids)) == 3
                                          and [n["value"] for n in k_hist] == ["v1", "v2", "v3"]
                                          and len(a.nodes) == 7),
        "I2_key_lookup_latest_and_history": (a.recall("k") == "v3" and a.recall_active("k") == "v3"
                                             and len(k_hist) == 3),
        "I3_node_id_exact_recall": ([a.recall_node(i) for i in k_ids] == ["v1", "v2", "v3"]
                                    and all(x in a.get_node(k_ids[0])
                                            for x in ("id", "key", "value", "version",
                                                      "supersedes", "status", "provenance"))),
        "I4_page0_duplicate_keys": (len(set(p_ids)) == 4
                                    and [a.recall_node(i) for i in p_ids] == page_vals
                                    and len(p54_hist) == 2
                                    and [n["value"] for n in p54_hist] == [461, 453]
                                    and a.recall(54) == 453),
        "I5_state_roundtrip": (len(b.nodes) == 7
                               and [b.recall_node(i) for i in k_ids] == ["v1", "v2", "v3"]
                               and [b.recall_node(i) for i in p_ids] == page_vals
                               and [n["value"] for n in b.history("k")] == ["v1", "v2", "v3"]),
        "I6_no_delete": (not hasattr(a, "delete") and not hasattr(b, "delete")
                         and len(a.nodes) == 7 and len(b.nodes) == 7),
    }
    res = {"note": "NSML-A5 unique node ID / duplicate-key version contract; library-level, NOT neural model; page0 keys [49,12,54,54] values [461,464,461,453]",
           "checks": checks, "passed": all(checks.values()),
           "k_ids": k_ids, "p_ids": p_ids, "p54_history": p54_hist,
           "recall_k": a.recall("k"), "recall_54": a.recall(54)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed": res["passed"], "checks": checks,
                      "k_ids": res["k_ids"], "p_ids": res["p_ids"],
                      "p54_values": [n["value"] for n in res["p54_history"]]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
