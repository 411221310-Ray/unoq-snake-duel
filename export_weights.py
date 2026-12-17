"""把 PyTorch 存檔轉成板子用的 numpy 權重：
    python export_weights.py models/a100_it1300.pt                      → board-app/python/weights.npz（float32）
    python export_weights.py 來源.pt 目的.npz --int8                     → int8 量化檔（權重存整數＋每個輸出通道一個 scale）
老師、蒸餾學生都能轉（網路大小從權重的形狀自動決定）。"""
import sys

import numpy as np
import torch

args = [a for a in sys.argv[1:] if not a.startswith("--")]
int8 = "--int8" in sys.argv
src = args[0] if len(args) > 0 else "models/a100_it1300.pt"
dst = args[1] if len(args) > 1 else "board-app/python/weights.npz"
ck = torch.load(src, map_location="cpu", weights_only=True)
arrays = {}
for k, v in ck["model"].items():
    v = v.float().numpy()
    if int8 and k.endswith("weight"):
        # 跟 distill_quant.quantize_int8 同一套：scale = 這個輸出通道最大的 |w| / 127，整數 = round(w / scale)
        scale = np.abs(v).max(axis=tuple(range(1, v.ndim)), keepdims=True) / 127
        scale[scale == 0] = 1.0
        arrays[k] = np.clip(np.round(v / scale), -127, 127).astype(np.int8)
        arrays[k + ".scale"] = scale.astype(np.float32)
    else:
        arrays[k] = v
arrays["res_blocks"] = np.array(ck["cfg"]["res_blocks"])
for k in ("height", "width", "start_len", "max_steps", "max_health", "n_food", "channels"):
    arrays[f"cfg_{k}"] = np.array(ck["cfg"][k])
np.savez(dst, **arrays)
n = sum(v.numel() for v in ck["model"].values())
print(f"wrote {dst}：{n:,} 個參數{'（int8）' if int8 else ''}")
