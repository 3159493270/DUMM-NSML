# -*- coding: utf-8 -*-
"""T5c: 小家伙 host + local smallest generative model assistant.
Local model: acestep-5Hz-lm-1.7B (Qwen3 1.7B, music LM; not a general chat model).
Assistant gets only a prompt; host final stays host; no host state/field writes.
3 seeds; toy; NOT a real big model / NOT full T5."""
import hashlib, json, os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from t3a_v5_video_car import load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t4_replay_continual import make_mapping
from t4c_slow_consolidation_4phase import build_ep
from t4e_long_pruning import load_ckpt
from t5a_contract import Host, shash

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t5c_local_assistant_results.json")
SEEDS = [20261401, 20261402, 20261403]
MODEL_PATH = r"G:\DSH RUN\ace-step\models\acestep-5Hz-lm-1.7B"


class LocalAssistant:
    role = "assistant"
    has_model = True
    got_state = False

    def __init__(self):
        self.calls = 0
        self.tok = AutoTokenizer.from_pretrained(MODEL_PATH)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
        self.model.eval()
        self.model_name = "acestep-5Hz-lm-1.7B (Qwen3 1.7B, music LM)"
        self.params = sum(p.numel() for p in self.model.parameters())

    def call(self, prompt):
        self.calls += 1
        msg = [{"role": "user", "content": prompt}]
        txt = self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        ids = self.tok(txt, return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=32, do_sample=False, pad_token_id=self.tok.eos_token_id)
        cand = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return {"source": "assistant", "local": True, "candidate": cand,
                "model": self.model_name, "note": "local small music LM, not a big chat model"}


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    assistant = LocalAssistant()
    res = {"note": "T5c: T4d host + local acestep-5Hz-lm-1.7B assistant; host final; no host state/field write; 3 seeds; toy; NOT a big chat model / NOT full T5",
           "model": assistant.model_name, "model_params": assistant.params,
           "model_path": MODEL_PATH, "video_cards_sha256": vsha, "runs": []}
    for seed in SEEDS:
        m = load_ckpt(seed); m.eval(); mapping = make_mapping(seed)
        ep = build_ep(cards, 4000 + seed % 100, "A", seed, mapping)
        host = Host(m)
        h = host.respond(ep, "host query")
        state_before = shash(m); mem_before = m.mem_field.detach().clone()
        a = assistant.call("你是外部副脑。请只给一句候选，不写任何记忆。问题：给一个音乐节奏的描述。")
        state_after = shash(m); mem_after = m.mem_field.detach().clone()
        row = {"seed": seed, "host": h, "assistant": a,
               "state_unchanged_around_assistant": state_before == state_after,
               "field_unchanged_around_assistant": bool(torch.equal(mem_before, mem_after)),
               "assistant_has_model": assistant.has_model,
               "assistant_got_state": assistant.got_state,
               "assistant_labeled": a.get("source") == "assistant",
               "host_final_source": h.get("source") == "host",
               "host_is_main": h.get("source") == "host" and a.get("source") == "assistant",
               "assistant_calls": assistant.calls,
               "candidate_nonempty": bool(str(a.get("candidate", "")).strip()),
               "role_host": host.role, "role_assistant": assistant.role}
        res["runs"].append(row)
        print("SEED", seed, "host", h, "assistant", repr(a.get("candidate", "")[:120]), flush=True)
    res["passed"] = all(r["state_unchanged_around_assistant"] and r["field_unchanged_around_assistant"]
                        and r["assistant_has_model"] and not r["assistant_got_state"]
                        and r["assistant_labeled"] and r["host_final_source"]
                        and r["host_is_main"] and r["candidate_nonempty"] for r in res["runs"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"], "elapsed_s": res["elapsed_s"],
                                "model_params": res["model_params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
