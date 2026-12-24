# -*- coding: utf-8 -*-
"""Minimal unified token field v0.

All modalities live in ONE flat token sequence/field: no 8-token page table, no
per-modality separate model/field. Each token gets a unique global id from its
(modality, native code), plus modality metadata for the field model.
Prototype only: token codebooks/quantizers are not trained; no capability claim.
"""
from dataclasses import dataclass, asdict
import json
from typing import Iterable, List, Tuple
import numpy as np

MODALITIES = ("text", "math", "image", "graphic", "audio", "video", "xiangyuan")
MODALITY_IDS = {m: i for i, m in enumerate(MODALITIES)}
STRIDE = 256
VOCAB_SIZE = len(MODALITIES) * STRIDE
OFFSET = {m: i * STRIDE for i, m in enumerate(MODALITIES)}


@dataclass
class FieldToken:
    token_id: int
    modality: str
    modality_id: int
    kind: str
    code: int
    position: int


class UnifiedTokenField:
    """One flat field; append-only. No page table / nsml_pages field."""

    def __init__(self):
        self.tokens: List[FieldToken] = []

    def append(self, modality: str, kind: str, code: int) -> FieldToken:
        if modality not in MODALITIES:
            raise ValueError("unknown modality: %r" % modality)
        code = int(code) % STRIDE
        t = FieldToken(token_id=OFFSET[modality] + code,
                       modality=modality, modality_id=MODALITY_IDS[modality],
                       kind=str(kind), code=code, position=len(self.tokens))
        self.tokens.append(t)
        return t

    def append_many(self, items: Iterable[Tuple[str, str, int]]) -> int:
        n0 = len(self.tokens)
        for m, k, c in items:
            self.append(m, k, c)
        return len(self.tokens) - n0

    def token_ids(self) -> np.ndarray:
        return np.array([t.token_id for t in self.tokens], dtype=np.int64)

    def modality_ids(self) -> np.ndarray:
        return np.array([t.modality_id for t in self.tokens], dtype=np.int64)

    def summary(self) -> dict:
        by_mod = {m: sum(1 for t in self.tokens if t.modality == m) for m in MODALITIES}
        by_kind = {}
        for t in self.tokens:
            by_kind[t.kind] = by_kind.get(t.kind, 0) + 1
        return {"total_tokens": len(self.tokens), "by_modality": by_mod,
                "by_kind": by_kind, "single_field": True, "page_table": False,
                "vocab_size": VOCAB_SIZE, "stride": STRIDE,
                "modalities": list(MODALITIES), "modality_ids": MODALITY_IDS}

    def assert_unified(self):
        assert isinstance(self.tokens, list)
        assert all(isinstance(t, FieldToken) for t in self.tokens)
        ids = [t.token_id for t in self.tokens]
        assert len(ids) == len(self.tokens)
        assert all(0 <= i < VOCAB_SIZE for i in ids)
        assert all(t.position == p for p, t in enumerate(self.tokens))
        assert not hasattr(self, "nsml_pages")
        assert not hasattr(self, "pages")
        return True

    def to_state(self) -> dict:
        return {"schema": "unified-token-field-v0", "single_field": True,
                "page_table": False, "vocab_size": VOCAB_SIZE, "stride": STRIDE,
                "modalities": list(MODALITIES), "tokens": [asdict(t) for t in self.tokens]}

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_state(), f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "UnifiedTokenField":
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        fld = cls()
        for d in s["tokens"]:
            t = FieldToken(**d)
            fld.tokens.append(t)
        fld.assert_unified()
        return fld

    def to_tensors(self, device="cpu"):
        import torch
        return (torch.tensor(self.token_ids(), dtype=torch.long, device=device).unsqueeze(0),
                torch.tensor(self.modality_ids(), dtype=torch.long, device=device).unsqueeze(0))
