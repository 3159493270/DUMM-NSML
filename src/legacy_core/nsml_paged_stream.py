# -*- coding: utf-8 -*-
"""NSML-A2 library-level streaming/paging contract (NOT neural model).
Simulates generation writing tokens into a bounded active window of pages:
page full -> seal page to archive + open new page; active window pressure ->
evict oldest page to dust (retained); all tokens recoverable; revive page.
"""
import copy, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "nsml_paged_stream_results.json")
PAGE_SIZE = 4
ACTIVE_PAGES = 2


class NSMLPagedStream:
    def __init__(self, page_size=PAGE_SIZE, active_pages=ACTIVE_PAGES):
        self.page_size = page_size
        self.active_pages = active_pages
        self.pages = {}
        self.active = []
        self.current = None
        self.next_page = 1
        self.token_count = 0

    def _new_page(self):
        pid = self.next_page
        self.next_page += 1
        self.pages[pid] = {"id": pid, "tokens": [], "status": "active",
                           "weight": 1.0, "provenance": "stream"}
        self.active.append(pid)
        self.current = pid
        # active page window pressure (recent pages, sealed or not): evict oldest to dust; never delete
        while len(self.active) > self.active_pages:
            victim = self.active[0]
            self.pages[victim]["status"] = "dust"
            self.active = self.active[1:]
        return pid

    def write(self, token):
        if self.current is None or len(self.pages[self.current]["tokens"]) >= self.page_size:
            if self.current is not None:
                self.pages[self.current]["status"] = "sealed"
            self._new_page()
        self.pages[self.current]["tokens"].append(token)
        self.token_count += 1
        return self.current

    def page_tokens(self, page_id):
        return list(self.pages[page_id]["tokens"])

    def all_tokens(self):
        out = []
        for pid in sorted(self.pages):
            out.extend(self.pages[pid]["tokens"])
        return out

    def revive_page(self, page_id):
        if page_id not in self.pages:
            raise KeyError(page_id)
        self.pages[page_id]["status"] = "active"
        self.pages[page_id]["weight"] = max(self.pages[page_id]["weight"], 1.0)
        if page_id not in self.active:
            self.active.append(page_id)
        while len(self.active) > self.active_pages:
            victim = next(i for i in self.active if i != page_id)
            self.pages[victim]["status"] = "dust"
            self.active = [i for i in self.active if i != victim]

    def state_dict(self):
        return copy.deepcopy({"page_size": self.page_size, "active_pages": self.active_pages,
                              "pages": self.pages, "active": self.active, "current": self.current,
                              "next_page": self.next_page, "token_count": self.token_count})

    def load_state_dict(self, sd):
        self.page_size = int(sd["page_size"]); self.active_pages = int(sd["active_pages"])
        # JSON serialization stringifies int keys; normalize page ids back to int
        self.pages = {int(k): copy.deepcopy(v) for k, v in sd["pages"].items()}
        for k, v in self.pages.items():
            v["id"] = int(k)
        self.active = [int(i) for i in sd["active"]]
        self.current = int(sd["current"]) if sd["current"] is not None else None
        self.next_page = int(sd["next_page"])
        self.token_count = int(sd["token_count"])


def run_contract():
    s = NSMLPagedStream(PAGE_SIZE, ACTIVE_PAGES)
    original = list(range(30))
    for t in original:
        s.write(t)
    all_tok = s.all_tokens()
    page_ids_after = sorted(s.pages)
    active_after = list(s.active)
    dust_ids = [i for i, p in s.pages.items() if p["status"] == "dust"]
    count_after = len(s.pages)
    # state roundtrip BEFORE revive (compare against pre-revive snapshot)
    sd = s.state_dict()
    s2 = NSMLPagedStream(); s2.load_state_dict(json.loads(json.dumps(sd, ensure_ascii=False)))
    # retrieve old page and revive
    p0_tokens = s.page_tokens(1)
    s.revive_page(1)
    revive_tokens = s.page_tokens(1)
    revive_active = 1 in s.active
    checks = {
        "I1_page_full_seal": (page_ids_after == [1, 2, 3, 4, 5, 6, 7, 8] and
                               all(len(s.pages[i]["tokens"]) == PAGE_SIZE for i in page_ids_after[:-1]) and
                               len(s.pages[page_ids_after[-1]]["tokens"]) == 30 % PAGE_SIZE),
        "I2_active_bounded_evicted_to_dust": (len(active_after) <= ACTIVE_PAGES and
                                              len(dust_ids) >= 1 and all(i in s.pages for i in dust_ids)),
        "I3_stream_lossless": (all_tok == original and s.token_count == 30 and
                               len(s.pages) == 8),
        "I4_old_page_recall_revive": (p0_tokens == original[:PAGE_SIZE] and
                                      revive_tokens == p0_tokens and revive_active),
        "I5_state_roundtrip": (s2.all_tokens() == original and
                               sorted(s2.pages) == page_ids_after and
                               [i for i, p in s2.pages.items() if p["status"] == "dust"] == dust_ids and
                               sorted(s2.active) == sorted(active_after)),
        "I6_no_delete": (not hasattr(s, "delete") and not hasattr(s2, "delete") and
                         len(s.pages) == 8 and all(i in s.pages for i in page_ids_after)),
    }
    return {"note": "NSML-A2 library-level streaming/page contract; NOT neural model evidence; page_size=4 active_pages=2; no delete; JSON state roundtrip",
            "page_size": PAGE_SIZE, "active_pages": ACTIVE_PAGES,
            "checks": checks, "passed": all(checks.values()),
            "token_count": s.token_count, "page_ids": page_ids_after,
            "active_after": active_after, "dust_ids": dust_ids,
            "all_tokens_equal": all_tok == original,
            "p0_tokens": p0_tokens, "revive_active": revive_active}


if __name__ == "__main__":
    res = run_contract()
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed": res["passed"], "checks": res["checks"],
                      "page_ids": res["page_ids"], "active_after": res["active_after"],
                      "dust_ids": res["dust_ids"], "all_tokens_equal": res["all_tokens_equal"]},
                     ensure_ascii=False, indent=1))
