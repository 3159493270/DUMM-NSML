# -*- coding: utf-8 -*-
"""NSML-A4 first-utterance bootstrap contract (library-level, NOT neural model).
A distributed little-guy creates its OWN local NSML store at first utterance,
with no external family NSML / RAG dependency.
"""
import ast, json, os
from nsml_archive_contract import NSMLArchive
from nsml_paged_stream import NSMLPagedStream

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "nsml_bootstrap_results.json")
STORE = os.path.join(HERE, "nsml_first_utterance_store.json")


def encode(text):
    return [ord(ch) for ch in text]


def decode(tokens):
    return "".join(chr(int(t)) for t in tokens)


class NativeNSMLModel:
    def __init__(self, model_id, store_path=STORE):
        self.model_id = model_id
        self.store_path = store_path
        self.bootstrapped = False
        self.utterances = 0
        self.archive = NSMLArchive(capacity=4)
        self.stream = NSMLPagedStream(page_size=4, active_pages=2)
        if os.path.exists(store_path):
            self.load()

    def save(self):
        payload = {
            "model_id": self.model_id,
            "bootstrapped": self.bootstrapped,
            "utterances": self.utterances,
            "archive": self.archive.state_dict(),
            "stream": self.stream.state_dict(),
        }
        with open(self.store_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False)

    def load(self):
        with open(self.store_path, encoding="utf-8") as f:
            p = json.load(f)
        self.model_id = p["model_id"]
        self.bootstrapped = bool(p["bootstrapped"])
        self.utterances = int(p["utterances"])
        self.archive.load_state_dict(p["archive"])
        self.stream.load_state_dict(p["stream"])

    def utter(self, user_text, model_text):
        created = not self.bootstrapped
        if created:
            self.archive.write("meta:model_id", self.model_id, "self-bootstrap")
            self.archive.write("meta:born_utterance", "first", "self-bootstrap")
            self.bootstrapped = True
        self.utterances += 1
        full = "U:" + user_text + "|A:" + model_text
        for t in encode("U:" + user_text):
            self.stream.write(t)
        for t in encode("A:" + model_text):
            self.stream.write(t)
        self.archive.write("utterance:%d" % self.utterances, full, "first-utterance" if created else "later-utterance")
        self.save()
        return created


def main():
    if os.path.exists(STORE):
        os.remove(STORE)
    m = NativeNSMLModel("little-guy-001", STORE)
    pre = {"exists": os.path.exists(STORE), "bootstrapped": m.bootstrapped,
           "nodes": len(m.archive.nodes), "tokens": m.stream.token_count}
    created = m.utter("你好", "你好，我在")
    first_tokens = list(m.stream.all_tokens())
    first_text = decode(first_tokens)
    first_archive = m.archive.recall("utterance:1")
    meta_id = m.archive.recall("meta:model_id")
    meta_born = m.archive.recall("meta:born_utterance")
    pages_first = sorted(m.stream.pages)
    tokens_after_first = m.stream.token_count
    # second, long utterance: forces page sealing / dusting in the active window
    long_text = "第二轮" + ("很长" * 100)
    m.utter("再说一遍", long_text)
    all_tokens = m.stream.all_tokens()
    all_text = decode(all_tokens)
    second_archive = m.archive.recall("utterance:2")
    tokens_after_second = m.stream.token_count
    active_after = list(m.stream.active)
    dust_after = [i for i, p in m.stream.pages.items() if p["status"] == "dust"]
    # reload from local file only
    m2 = NativeNSMLModel("ignored-on-load", STORE)
    reload_tokens = m2.stream.all_tokens()
    reload_first = m2.archive.recall("utterance:1")
    reload_meta_id = m2.archive.recall("meta:model_id")
    reload_second = m2.archive.recall("utterance:2")
    raw = open(STORE, encoding="utf-8").read()
    loaded = json.loads(raw)
    # AST check (avoid matching the forbidden words inside this source itself)
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module or "")
    no_net = not any(mn.split(".")[0] in ("requests", "urllib", "http", "httpx", "socket") for mn in mods)
    checks = {
        "I1_prebirth_empty": (not pre["exists"] and pre["bootstrapped"] is False
                              and pre["nodes"] == 0 and pre["tokens"] == 0),
        "I2_first_utterance_bootstraps": (created is True and m.bootstrapped is True
                                          and os.path.exists(STORE)
                                          and len(m.archive.nodes) >= 3
                                          and tokens_after_first > 0
                                          and meta_id == "little-guy-001" and meta_born == "first"),
        "I3_first_written_lossless": (first_text == "U:你好A:你好，我在"
                                      and first_archive == "U:你好|A:你好，我在"),
        "I4_append_paging_no_loss": (len(all_tokens) == tokens_after_second
                                     and all_text == "U:你好A:你好，我在U:再说一遍A:" + long_text
                                     and m.archive.recall("utterance:1") == "U:你好|A:你好，我在"
                                     and second_archive == "U:再说一遍|A:" + long_text
                                     and len(active_after) <= 2
                                     and len(dust_after) >= 1),
        "I5_local_reload": (m2.bootstrapped is True and reload_tokens == all_tokens
                            and m2.archive.recall("utterance:1") == reload_first
                            and reload_meta_id == "little-guy-001"
                            and reload_second == second_archive),
        "I6_no_external_dependency": (no_net and "store_path" not in loaded
                                      and "http" not in raw and "://" not in raw
                                      and "rag" not in raw.lower()),
    }
    res = {
        "note": "NSML-A4 first-utterance self-bootstrap contract; library-level, NOT neural model; local store; no external family NSML/RAG",
        "store_file": os.path.basename(STORE), "store_bytes": os.path.getsize(STORE),
        "pre": pre, "created": created, "tokens_after_first": tokens_after_first,
        "tokens_after_second": tokens_after_second,
        "pages_first": pages_first, "active_after": active_after, "dust_after": dust_after,
        "first_text": first_text, "all_text_len": len(all_text),
        "checks": checks, "passed": all(checks.values()),
    }
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed": res["passed"], "checks": res["checks"],
                      "pre": res["pre"], "created": res["created"],
                      "tokens_after_first": res["tokens_after_first"],
                      "tokens_after_second": res["tokens_after_second"],
                      "active_after": res["active_after"],
                      "dust_after": res["dust_after"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
