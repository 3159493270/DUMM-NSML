# -*- coding: utf-8 -*-
"""Prototype: non-token candidate-相元 page for 小家伙 NSML (candidate layer).
Stores a continuous rule vector / low-rank delta + provenance/confidence/status,
NOT token IDs. Candidate only; not a certified/frozen 相元; not wired into the
20M model yet.  This is the first schema for the temporary NSML candidate layer.
"""
import json, os, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class CandidateRulePage:
    status = "candidate"          # never "certified"/"frozen"
    is_token = False

    def __init__(self, rule_vec, source="", confidence=0.0, version=1, meta=None):
        self.rule_vec = np.asarray(rule_vec, dtype=np.float32).reshape(-1)
        self.source = str(source)
        self.confidence = float(confidence)
        self.version = int(version)
        self.meta = dict(meta or {})
        self.status = "candidate"
        if self.rule_vec.size == 0:
            raise ValueError("empty rule_vec")

    def to_dict(self):
        return {"status": self.status, "is_token": False, "rule_vec": self.rule_vec.tolist(),
                "source": self.source, "confidence": self.confidence,
                "version": self.version, "meta": self.meta}

    @classmethod
    def from_dict(cls, d):
        return cls(d["rule_vec"], d.get("source", ""), d.get("confidence", 0.0),
                   d.get("version", 1), d.get("meta", {}))

    def save(self, path):
        tmp = path + ".tmp.npz"
        np.savez(tmp, rule_vec=self.rule_vec, source=self.source,
                 confidence=self.confidence, version=self.version,
                 meta=json.dumps(self.meta, ensure_ascii=False))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["rule_vec"], str(z["source"]), float(z["confidence"]),
                   int(z["version"]), json.loads(str(z["meta"])))


def selftest():
    p = CandidateRulePage(np.linspace(-1, 1, 32, dtype=np.float32), source="image_field",
                          confidence=0.42, meta={"field": "image", "counterfactual": "pending"})
    path = os.path.join(HERE, "nsml_candidate_page_v0.npz")
    p.save(path); q = CandidateRulePage.load(path)
    exact = bool(np.array_equal(p.rule_vec, q.rule_vec))
    res = {"status": "candidate", "is_token": False, "nontoken_roundtrip_exact": exact,
           "rule_dim": int(q.rule_vec.size), "confidence": q.confidence,
           "promoted": False, "note": "candidate page schema only; not certified/frozen 相元; not wired into 20M"}
    open(os.path.join(HERE, "nsml_candidate_page_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    selftest()
