# -*- coding: utf-8 -*-
"""NSML-A1 library-level contract test (NOT a neural model / NOT T2c/T3U).
Checks: append-only nodes, version/supersedes, active-window capacity vs archive,
decay/dust without deletion, archive recall/reactivation, state_dict roundtrip.
"""
import copy, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "nsml_archive_contract_results.json")
CAPACITY = 4


class NSMLArchive:
    """Non-destructive memory archive.

    nodes: id -> {id,key,value,version,supersedes,status,weight,provenance}
    status: active | dust | superseded
    There is deliberately no delete method. Active slots are only a view.
    """
    def __init__(self, capacity=CAPACITY):
        self.capacity = capacity
        self.nodes = {}
        self.active_ids = []
        self.next_id = 1

    def _active(self):
        return [i for i in self.active_ids if self.nodes[i]["status"] == "active"]

    def _trim_active(self):
        # Evict oldest active node(s) into dust; never delete the node.
        while len(self._active()) > self.capacity:
            victim = next(i for i in self.active_ids if self.nodes[i]["status"] == "active")
            self.nodes[victim]["status"] = "dust"
            self.active_ids = [i for i in self.active_ids if i != victim]

    def _history_nodes(self, key):
        return [n for n in self.nodes.values() if n["key"] == key]

    def write(self, key, value, provenance=""):
        prev = self._history_nodes(key)
        latest = max(prev, key=lambda n: n["version"]) if prev else None
        node = {
            "id": self.next_id, "key": key, "value": value,
            "version": (latest["version"] + 1) if latest else 1,
            "supersedes": latest["id"] if latest else None,
            "status": "active", "weight": 1.0,
            "provenance": provenance,
        }
        if latest is not None and latest["status"] == "active":
            latest["status"] = "superseded"
            self.active_ids = [i for i in self.active_ids if i != latest["id"]]
        self.nodes[node["id"]] = node
        self.active_ids.append(node["id"])
        self.next_id += 1
        self._trim_active()
        return node["id"]

    def recall_active(self, key):
        cand = [n for n in self.nodes.values()
                if n["key"] == key and n["status"] == "active"]
        if not cand:
            return None
        return max(cand, key=lambda n: n["version"])["value"]

    def recall(self, key):
        """Recall from archive too (normally the newest version); does not require active."""
        cand = self._history_nodes(key)
        if not cand:
            return None
        return max(cand, key=lambda n: n["version"])["value"]

    def history(self, key):
        return [copy.deepcopy(n) for n in sorted(self._history_nodes(key), key=lambda n: n["version"])]

    def get_node(self, node_id):
        """Stable node ID lookup: no key ambiguity; returns a copy of the node."""
        return copy.deepcopy(self.nodes[int(node_id)])

    def recall_node(self, node_id):
        return self.get_node(node_id)["value"]

    def decay(self, rate=0.5, dust_below=0.5):
        """Downweight all nodes; low-weight active nodes become dust (never deleted)."""
        for n in self.nodes.values():
            n["weight"] *= rate
        for n in self.nodes.values():
            if n["status"] == "active" and n["weight"] < dust_below:
                n["status"] = "dust"
                self.active_ids = [i for i in self.active_ids if i != n["id"]]

    def revive(self, node_id):
        if node_id not in self.nodes:
            raise KeyError(node_id)
        n = self.nodes[node_id]
        n["status"] = "active"
        n["weight"] = max(n["weight"], 1.0)
        if node_id not in self.active_ids:
            self.active_ids.append(node_id)
        self._trim_active()

    def state_dict(self):
        return copy.deepcopy({"capacity": self.capacity, "next_id": self.next_id,
                              "active_ids": list(self.active_ids), "nodes": self.nodes})

    def load_state_dict(self, sd):
        self.capacity = int(sd["capacity"])
        self.next_id = int(sd["next_id"])
        self.active_ids = [int(i) for i in sd["active_ids"]]
        # JSON serialization stringifies int keys; normalize node ids back to int
        self.nodes = {int(k): copy.deepcopy(v) for k, v in sd["nodes"].items()}
        for k, v in self.nodes.items():
            v["id"] = int(k)

    def summary(self):
        return {"node_count": len(self.nodes), "active_ids": list(self.active_ids),
                "statuses": {str(i): n["status"] for i, n in self.nodes.items()},
                "values": {str(i): n["value"] for i, n in self.nodes.items()}}


def run_contract():
    a = NSMLArchive(capacity=CAPACITY)
    ids0 = {k: a.write(k, "v%d" % k, "initial") for k in range(4)}
    n4 = a.write(2, "v2_new", "correction")
    old2_ids = [n["id"] for n in a.history(2)]
    old2 = a.history(2)[0]
    # write a 5th key -> capacity eviction of oldest active node (k0)
    n5 = a.write(4, "v4", "evict-test")
    after_evict = a.summary()
    evicted_ids = [i for i, n in a.nodes.items() if n["status"] == "dust"]
    # decay twice; all weights drop; dust/archived remain
    a.decay(0.5); a.decay(0.5)
    after_decay = a.summary()
    count_after_decay = len(a.nodes)
    recall_archived = {k: a.recall(k) for k in range(5)}
    # revive the evicted k0 node (if present); old value returns to active
    k0_node = old2  # placeholder replaced below
    k0_node = a.history(0)[0]
    a.revive(k0_node["id"])
    revive_val = a.recall_active(0)
    # state roundtrip
    sd = a.state_dict()
    b = NSMLArchive(); b.load_state_dict(json.loads(json.dumps(sd, ensure_ascii=False)))
    roundtrip_hist2 = b.history(2)
    roundtrip_recall = {k: b.recall(k) for k in range(5)}
    roundtrip_status = b.summary()["statuses"]
    # no deletion API
    no_delete = not hasattr(a, "delete") and not hasattr(b, "delete")
    # invariants
    checks = {
        "I1_version_no_delete": (len(old2_ids) == 2 and old2["status"] == "superseded"
                                 and old2["value"] == "v2"
                                 and any(n["value"] == "v2_new" for n in a.history(2))),
        "I2_active_capacity_and_dust": (len(after_evict["active_ids"]) <= CAPACITY
                                        and len(evicted_ids) >= 1
                                        and all(i in a.nodes for i in evicted_ids)),
        "I3_decay_no_delete": (count_after_decay == 6
                               and all(v is not None for v in recall_archived.values())),
        "I4_revive": (revive_val == "v0" and 0 in [a.nodes[i]["key"] for i in a.active_ids]),
        "I5_state_roundtrip": (len(roundtrip_hist2) == 2 and roundtrip_hist2[0]["value"] == "v2"
                               and roundtrip_recall == recall_archived
                               and roundtrip_status == a.summary()["statuses"]),
        "I6_no_delete": no_delete and len(a.nodes) == 6,
    }
    return {
        "note": "NSML-A1 library-level archive/dust/revive contract; NOT neural model evidence, NOT T2c/T3U; no delete method; state roundtrip via JSON dict",
        "capacity": CAPACITY, "node_count": len(a.nodes),
        "checks": checks, "passed": all(checks.values()),
        "old2_ids": old2_ids, "evicted_ids": evicted_ids,
        "after_evict": after_evict, "after_decay": after_decay,
        "recall_archived": {str(k): v for k, v in recall_archived.items()},
        "revive_val": revive_val,
        "roundtrip_recall": {str(k): v for k, v in roundtrip_recall.items()},
    }


if __name__ == "__main__":
    res = run_contract()
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed": res["passed"], "checks": res["checks"],
                      "node_count": res["node_count"], "evicted_ids": res["evicted_ids"],
                      "recall_archived": res["recall_archived"]}, ensure_ascii=False, indent=1))
