# -*- coding: utf-8 -*-
"""E3m：E3l 协议新 seeds 3/4/5 复现。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v44_e3d_modality_adapter import AdapterGPT
from v51_e3l_mixed12 import run

OUT = os.path.join(HERE, "v51b_e3m_results.json")


def main():
    res = {"note": "E3m E3l replication seeds 3/4/5; shared vs adapter; not full E3/AGI", "runs": {}}
    for name, cls, variant in (("shared_full", UnifiedTokenGPT, "full"), ("shared_no_memory", UnifiedTokenGPT, "no_memory"),
                               ("shared_corrupt", UnifiedTokenGPT, "corrupt"), ("adapter_full", AdapterGPT, "full")):
        accs = [round(run(cls, s, variant), 3) for s in (3, 4, 5)]
        res["runs"][name] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(name, res["runs"][name], flush=True)
    sf = res["runs"]["shared_full"]["mean"]; nm = res["runs"]["shared_no_memory"]["mean"]
    co = res["runs"]["shared_corrupt"]["mean"]; ad = res["runs"]["adapter_full"]["mean"]
    res["passed_prereg"] = bool(sf >= 0.75 and nm <= 0.35 and co <= 0.45 and sf >= ad - 0.05)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
