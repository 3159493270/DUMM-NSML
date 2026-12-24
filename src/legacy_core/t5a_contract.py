# -*- coding: utf-8 -*-
"""T5a contract smoke: 小家伙 host; MockAssistant only gets prompt, no model/state;
host final output; assistant cannot write state/mem_field. NOT a real big model."""
import hashlib, json, os, time, torch
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep, POOLS, eval_ph
from t4e_long_pruning import load_ckpt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t5a_contract_results.json")
SEEDS = [20261401, 20261402, 20261403]


def shash(model):
    h = hashlib.sha256()
    for n, p in model.state_dict().items():
        h.update(n.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class MockAssistant:
    role = "assistant"
    has_model = False
    got_state = False
    def __init__(self):
        self.calls = 0
    def call(self, prompt):
        self.calls += 1
        return {"source": "assistant", "mock": True,
                "candidate": "MOCK-ASSISTANT: " + str(prompt)[:60]}


class Host:
    role = "host"
    def __init__(self, model):
        self.model = model
    def respond(self, ep, prompt):
        out = self.model.run(ep)
        m = ep["loss_mask"]
        pred = int(out["logits"][m].argmax(-1)[0])
        return {"source": "host", "pred": pred}


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T5a host/assistant contract smoke with MockAssistant; NOT a real big model; 3 seeds; 小家伙 host",
           "video_cards_sha256": vsha, "runs": []}
    for seed in SEEDS:
        m = load_ckpt(seed); m.eval()
        mapping = make_mapping(seed)
        ep = build_ep(cards, 4000 + seed % 100, "A", seed, mapping)
        host = Host(m); assistant = MockAssistant()
        # host first
        h = host.respond(ep, "host query")
        state_before = shash(m); mem_before = m.mem_field.detach().clone()
        # assistant only gets prompt
        a = assistant.call("please assist with query; no weights/state")
        state_after = shash(m); mem_after = m.mem_field.detach().clone()
        row = {"seed": seed, "host": h, "assistant": a,
               "state_unchanged_around_assistant": state_before == state_after,
               "field_unchanged_around_assistant": bool(torch.equal(mem_before, mem_after)),
               "assistant_no_model": assistant.has_model is False,
               "assistant_got_state": assistant.got_state,
               "assistant_labeled": a.get("source") == "assistant",
               "host_final_source": h.get("source") == "host",
               "host_is_main": h.get("source") == "host" and a.get("source") == "assistant",
               "assistant_calls": assistant.calls,
               "role_host": host.role, "role_assistant": assistant.role}
        res["runs"].append(row)
        print("SEED", seed, "host", h, "assistant", a, "state", row["state_unchanged_around_assistant"],
              "field", row["field_unchanged_around_assistant"], flush=True)
    res["passed"] = all(r["state_unchanged_around_assistant"] and r["field_unchanged_around_assistant"]
                        and r["assistant_no_model"] and not r["assistant_got_state"]
                        and r["assistant_labeled"] and r["host_final_source"]
                        and r["host_is_main"] and r["assistant_calls"] == 1 for r in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
