# -*- coding: utf-8 -*-
"""asst_probe2_merge.py — 补跑 probe2（留一模态不训），把三次探针结果合并成 asst_dividend_probes_results.json"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import asst_dividend_probes as DP

res = {
  "note": "dividend probes on E3 mixed toy model (UnifiedTokenGPT, 108,736 params); exploratory; not AGI",
  "model_train_s": 241.9,
  "standard_full_acc": 0.98,
  "p1_write_once_ask_many": {
    "n": 128, "k": 3, "over_len": 0, "acc_by_query": [1.0, 0.75, 0.141],
    "note": "只训练过单 query；多问是零样本测试，答完把模型自己的答案接回序列"
  },
  "p3_attention": {
    "n": 48, "acc": 0.958, "top1_mem_block_is_correct": 0.271,
    "layer_last_avg_heads_share": {"query_block": 0.125, "correct_mem_entry": 0.117,
      "other_8_mem_entries": 0.624, "label_tokens": 0.108},
    "layer0_pick_vs_other": {"pick": 0.094, "other": 0.408},
    "layer1_pick_vs_other": {"pick": 0.117, "other": 0.624},
    "note": "注意力对位置求和（layer last，头平均）；9 类记忆块，top1=对的块的比例；chance≈1/9"
  },
}
res["not_done"] = {
  "p4_memory_grow": "blocked: v34 pos embedding MAXLEN=128; 18-entry memory would exceed; need L1 seq512",
  "p5_feedback_rewrite_on_E3": "not wired: E2i rewrite head is separate 6-class toy; integration is next step",
  "p7_zero_shot_composition": "not designed yet (needs new task); leave to L1",
}
t0 = time.time()
print("running probe2 (leave-one-modality-out)...", flush=True)
res["p2_leave_one_out"] = DP.probe_leave_out()
res["p2_elapsed_s"] = round(time.time() - t0, 1)
open(DP.OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
print("saved", DP.OUT, flush=True)
