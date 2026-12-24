# -*- coding: utf-8 -*-
"""L1N：中文怪谈小说字符 LM 喂食（故事级 train/dev）；toy，非 AGI/大模型。"""
import json, os, random, sys, time, math
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); EXT = os.path.join(ROOT, "教材", "扩展", "v7")
sys.path.insert(0, HERE)
from asst_school_L1 import SchoolL1GPT

OUT_R = os.path.join(HERE, "asst_school_novel_results.json")
STEPS = 300; BATCH = 8; LR = 5e-4; SEQ = 128; STRIDE = 96
SEEDS = [20261221, 20261222, 20261223]


def chunks_for(text, ids, stride=STRIDE):
    arr = [ids[c] for c in text if c in ids]
    return [arr[i:i + SEQ] for i in range(0, max(0, len(arr) - SEQ + 1), stride) if len(arr[i:i + SEQ]) == SEQ]


def to_tensor(chunks):
    out = []
    for c in chunks:
        out.append([1] + c)  # BOS + chunk
    return torch.tensor(out, dtype=torch.long)


def main():
    data = json.load(open(os.path.join(EXT, "novel_cards.json"), encoding="utf-8"))
    vocab = json.load(open(os.path.join(EXT, "novel_vocab.json"), encoding="utf-8"))["vocab"]
    inv = {int(v): k for k, v in vocab.items()}; V = len(vocab)
    tr, dv = [], []
    for c in data["cards"]:
        ch = chunks_for(c["text"], vocab)
        (tr if c["split"] == "train" else dv).extend(ch)
    Ttr = to_tensor(tr); Tdv = to_tensor(dv)
    # unigram baseline（train 字符频率）
    counts = torch.zeros(V, dtype=torch.float32)
    for c in tr:
        for x in c: counts[x] += 1
    prob = (counts + 1e-6) / (counts.sum() + 1e-6 * V)
    uni_ce = float(-(counts / max(1.0, float(counts.sum()))) @ torch.log(prob))
    print("V", V, "train_chunks", len(tr), "dev_chunks", len(dv), "unigram_ce", round(uni_ce, 4), flush=True)
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    torch.manual_seed(0); m0 = SchoolL1GPT(V); params = sum(p.numel() for p in m0.parameters()); del m0
    res = {"note": "L1N Chinese story char LM; story-level 9 train/3 dev; toy; NOT AGI/LLM",
           "pre_registration": "L1N-小说线-pre-registration-20261221.md", "device": str(device), "params": params,
           "V": V, "train_chunks": len(tr), "dev_chunks": len(dv), "unigram_ce": round(uni_ce, 4),
           "steps": STEPS, "seeds": SEEDS, "runs": []}
    all_pass = True
    for seed in SEEDS:
        torch.manual_seed(seed); rng = random.Random(seed)
        m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR); t0 = time.time(); losses = []
        for step in range(STEPS):
            idx = torch.randint(0, len(Ttr), (BATCH,))
            x = Ttr[idx, :-1].to(device); y = Ttr[idx, 1:].to(device)
            loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        m.eval(); dl = []
        with torch.no_grad():
            for i in range(0, len(Tdv), 8):
                x = Tdv[i:i + 8, :-1].to(device); y = Tdv[i:i + 8, 1:].to(device)
                dl.append(float(F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).detach().cpu()))
        dev_ce = round(sum(dl) / len(dl), 4)
        passed = bool(dev_ce < uni_ce)
        all_pass = all_pass and passed
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "train_loss_last": round(losses[-1], 4),
               "train_loss_mean_last16": round(sum(losses[-16:]) / 16, 4), "dev_ce": dev_ce, "unigram_ce": round(uni_ce, 4),
               "passed_seed": passed}
        res["runs"].append(run)
        print("SEED_DONE", seed, run, flush=True)
    res["all_seeds_passed"] = bool(all_pass); res["passed_prereg"] = bool(all_pass)
    res["mean_dev_ce"] = round(sum(r["dev_ce"] for r in res["runs"]) / len(SEEDS), 4)
    res["mean_train_loss_last16"] = round(sum(r["train_loss_mean_last16"] for r in res["runs"]) / len(SEEDS), 4)
    open(OUT_R, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("params", "V", "unigram_ce", "mean_dev_ce", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
