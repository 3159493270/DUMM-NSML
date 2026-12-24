# -*- coding: utf-8 -*-
"""NSML 最小持久化后端（JSONL）：memory token blocks + trust/source/time。
只做本地最小实现；不读写 G:\\_memory 女性记忆库；不冒充生产 NSML。"""
import hashlib, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "nsml_store.jsonl")


class NSMLStore:
    def __init__(self, path=DEFAULT_PATH):
        self.path = path
        if not os.path.exists(path):
            open(path, "w", encoding="utf-8").close()
    def _append(self, obj):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    def write(self, block_id, tokens, trust=0.5, source="local", meta=None):
        obj = {"id": str(block_id), "tokens": [int(x) for x in tokens],
               "meta": {"trust": float(trust), "source": source, "time": round(time.time(), 3)}}
        if meta: obj["meta"].update(meta)
        self._append(obj)
        return obj
    def load(self):
        out = []
        if not os.path.exists(self.path): return out
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip(): out.append(json.loads(line))
        return out
    def trust_filter(self, blocks=None, threshold=0.5):
        blocks = self.load() if blocks is None else blocks
        return [b for b in blocks if float(b.get("meta", {}).get("trust", 0.0)) >= float(threshold)]
    def replay_round(self, threshold=0.5):
        kept = self.trust_filter(threshold=threshold)
        return {"kept": len(kept), "total": len(self.load()), "blocks": kept}
    def token_hash(self, tokens):
        h = hashlib.sha256(); [h.update(int(x).to_bytes(4, "little", signed=True)) for x in tokens]
        return h.hexdigest()[:16]
