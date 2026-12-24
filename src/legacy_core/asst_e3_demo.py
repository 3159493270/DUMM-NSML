# -*- coding: utf-8 -*-
"""asst_e3_demo.py — E3 混模态模型的“身体”演示：
加载 asst_e3o_weights_seed3.pt（5000 步，混合 9 类题），给一局随机的
[WRITE] 9×(key+label) [QUERY] key → 打印模型答的 label 与正确答案。
"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos, batch, LB

W = os.path.join(HERE, "asst_e3o_weights_seed3.pt")

def main():
    ck = torch.load(W, map_location="cpu")
    m = UnifiedTokenGPT(); m.load_state_dict(ck["state_dict"]); m.eval()
    P = get_protos(); g = torch.Generator().manual_seed(7)
    X, T, Y, pos = batch(P, 4, g, "full")
    with torch.no_grad():
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
    for i in range(4):
        print(f"ep{i}: want label id {int(Y[i])}  got {int(pred[i])}  {'OK' if int(pred[i]) == int(Y[i]) else 'WRONG'}")
    print("acc", round(float((pred == Y).float().mean()), 3), "| weights", os.path.basename(W))

if __name__ == "__main__":
    main()
