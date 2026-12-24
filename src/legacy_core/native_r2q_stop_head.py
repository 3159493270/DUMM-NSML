# -*- coding: utf-8 -*-
"""native_r2q_stop_head.py: R2q — add a linear stop head on frozen R2p hidden state to decide
when a multimodal label ends; evaluate open-vocab label exact. No backbone update, no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2g_multimodal_label as G

OUT = os.path.join(HERE, "native_r2q_stop_head_results.json")
CKPT = os.path.join(HERE, "ckpt_r2p_eos", "seed20261221_trained.pt")
CHUNK = 64


def hidden_seq(m, ids):
    with torch.no_grad():
        h, _ = m.gru(m.embed(torch.tensor(ids, dtype=torch.long))[None])
        h = h[0]
        act = F.relu(h @ m.dyn_in.t()) * m.dyn_active.float()
        return (h + act @ m.dyn_out.t()).detach()


def train_stop_head(m, items):
    xs = []; ys = []
    for chunk, plen, label, mod in items:
        h = hidden_seq(m, chunk); pos = plen + len(label) - 1  # last label token position
        if pos >= h.shape[0]: continue
        xs.append(h); yy = torch.zeros(h.shape[0], 1); yy[pos] = 1.0; ys.append(yy)
    X = torch.cat(xs, 0); Y = torch.cat(ys, 0)
    head = nn.Linear(N.D, 1); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(1000):
        loss = F.binary_cross_entropy_with_logits(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    return head


def gen_stop(m, head, prompt, max_new=48, thr=0.5):
    m.field_ids = torch.tensor(prompt, dtype=torch.long); out = []
    with torch.no_grad():
        for _ in range(max_new):
            ids = m._ctx(); h = hidden_seq(m, ids)[-1]; stop = torch.sigmoid(head(h[None]))[0, 0].item()
            if out and stop > thr: break
            lg = m._op(ids)[-1]; nxt = int(torch.argmax(lg[:256]).item())
            if nxt == 0: break
            out.append(nxt); m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
    return bytes(out).decode("utf-8", errors="ignore").strip("\x00 ")


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    items = G.load_items("train"); head = train_stop_head(m, items)
    # threshold sweep on dev, but report thresholds [0.5,0.7,0.9]
    dev = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        dev[mod] = [(c, str(c.get("title", ""))) for c in cards if c.get("split") == "dev"]
    res = {"note": "R2q stop head on frozen R2p hidden; open-vocab label generation; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()), "thresholds": {}}
    for thr in (0.3, 0.5, 0.7, 0.9):
        out = {}
        for mod, cards in dev.items():
            ex = 0; samples = []
            for c, want in cards:
                toks = [int(t) & 255 for t in c.get("tokens", [])]
                tok_len = max(0, CHUNK - 4 - len(list(want.encode("utf-8"))))
                prompt = [N.MOD[mod][0]] + (toks[-tok_len:] if tok_len else []) + [N.EOS, N.TAG_TEXT]
                got = gen_stop(m, head, prompt, 48, thr)
                if got == want: ex += 1
                if len(samples) < 2: samples.append({"want": want, "got": got})
            out[mod] = {"exact": round(ex / max(1, len(cards)), 4), "samples": samples}
        out["mean_exact"] = round(sum(out[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
        res["thresholds"][str(thr)] = out
        print("thr", thr, "mean", out["mean_exact"], {k: out[k]["exact"] for k in ("music", "video", "image")}, flush=True)
    res["text_dev_ce"] = R2.text_ce(m, True, True)
    res["read_only"] = True; res["comments_posted"] = 0
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
