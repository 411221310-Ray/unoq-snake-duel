"""
筆電上執行：匯出 ONNX → 核對輸出 → 產生校準／評估盤面 → 靜態量化成 int8。

    python int8_bench/prepare.py          # 需要 torch、onnx、onnxruntime

產出：
    board-app/python/teacher_int8.onnx、student.onnx      板子上用的兩個模型
    int8_bench/out/teacher_fp32.onnx、boards.npz          比較用的原版老師、1 萬個評估盤面
"""
from __future__ import annotations

import collections
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import distill_quant as dq  # noqa: E402
import snake_duel as sd  # noqa: E402

OUT = os.path.join(ROOT, "int8_bench", "out")
APP = os.path.join(ROOT, "board-app", "python")
FILES = {"teacher": os.path.join(OUT, "teacher_fp32.onnx"), "student": os.path.join(APP, "student.onnx"),
         "int8": os.path.join(APP, "teacher_int8.onnx")}
DEV = torch.device("cpu")
CALIB_SEED, EVAL_SEED = 101, 202          # 校準和評估用不同的種子
N_CALIB, N_EVAL = 1024, 10_000


def load_teacher():
    ck = torch.load(os.path.join(ROOT, "models", "teacher_best.pt"), map_location=DEV, weights_only=True)
    net = sd.make_net(sd.Config(**ck["cfg"]), DEV).eval()
    net.load_state_dict(ck["model"])
    return net


@torch.no_grad()
def make_boards(teacher, student, seed: int, count: int, envs: int = 256, steps: int = 200):
    """一半的局是老師對老師，一半是老師對學生；依機率抽方向，盤面才夠多樣。
    最後從所有盤面（兩條蛇的視角都算）隨機抽 count 個不重複的。"""
    torch.manual_seed(seed)
    env = sd.SnakeDuel(envs, teacher.cfg, DEV, seed=seed)
    O, L = [], []
    half = envs // 2
    for _ in range(steps):
        obs, legal = env.observe(), env.legal()
        O.append(obs.flatten(0, 1).numpy().copy())
        L.append(legal.flatten(0, 1).numpy().copy())
        logits = teacher(obs.flatten(0, 1))[0].view(envs, 2, 4)
        logits[half:, 1] = student(obs[half:, 1])[0]
        env.step(torch.distributions.Categorical(logits=sd.masked_logits(logits, legal)).sample())
    O, L = np.concatenate(O), np.concatenate(L)
    pick = np.random.default_rng(seed).permutation(len(O))
    seen, keep = set(), []
    for i in pick:
        k = O[i].tobytes() + L[i].tobytes()
        if k not in seen:
            seen.add(k)
            keep.append(i)
        if len(keep) == count * 2:        # 多留一些，等一下還要扣掉和校準重複的
            break
    return O[keep], L[keep]


class Reader(CalibrationDataReader):
    def __init__(self, obs):
        self.it = iter([{"obs": o[None]} for o in obs])

    def get_next(self):
        return next(self.it, None)


def export(net, path):
    # 固定一次算一個盤面，跟板子上實際對戰時一樣
    torch.onnx.export(net, torch.zeros(1, 12, 8, 13), path, input_names=["obs"],
                      output_names=["logits", "value"], opset_version=17, dynamo=False)
    onnx.checker.check_model(path)


def run_all(path, obs):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    r = [s.run(None, {"obs": o[None]}) for o in obs]
    return np.concatenate([x[0] for x in r]), np.concatenate([x[1].reshape(1) for x in r])


def main():
    os.makedirs(OUT, exist_ok=True)
    teacher = load_teacher()
    student = dq.load_student(os.path.join(ROOT, "models", "student.pt"), DEV)
    print(f"參數：老師 {dq.n_params(teacher):,}、學生 {dq.n_params(student):,}")

    t = time.time()
    co, cl = make_boards(teacher, student, CALIB_SEED, N_CALIB)
    co, cl = co[:N_CALIB], cl[:N_CALIB]
    eo, el = make_boards(teacher, student, EVAL_SEED, N_EVAL)
    calib_keys = {o.tobytes() for o in co}
    fresh = np.array([o.tobytes() not in calib_keys for o in eo])
    print(f"評估候選 {len(eo)} 個，扣掉和校準重複的 {int((~fresh).sum())} 個")
    eo, el = eo[fresh][:N_EVAL], el[fresh][:N_EVAL]
    assert len(eo) == N_EVAL and len(co) == N_CALIB
    print(f"盤面：校準 {len(co)}、評估 {len(eo)}（{time.time()-t:.0f} 秒）")

    # 匯出，核對 ONNX 和 PyTorch
    ref = {}
    for name, net in (("teacher", teacher), ("student", student)):
        path = FILES[name]
        export(net, path)
        lo, va = run_all(path, eo[:2000])
        with torch.no_grad():
            tl, tv = (x.numpy() for x in net(torch.from_numpy(eo)))
        ref[name] = tl
        same = (np.where(el[:2000], lo, -1e9).argmax(1) == np.where(el[:2000], tl[:2000], -1e9).argmax(1)).mean()
        print(f"{name}：ONNX 和 PyTorch 的 logits 最大差 {np.abs(lo-tl[:2000]).max():.2e}、"
              f"value 最大差 {np.abs(va-tv[:2000]).max():.2e}、同方向 {same:.2%}（2000 個盤面）")

    # 「只量化權重、用 float32 計算」版的 logits，當對照
    with torch.no_grad():
        wq = dq.quantize_int8(teacher)[0](torch.from_numpy(eo))[0].numpy()
    np.savez_compressed(os.path.join(OUT, "boards.npz"), obs=eo, legal=el, torch_teacher=ref["teacher"],
                        torch_student=ref["student"], torch_weight_only=wq)

    # 靜態量化：權重每個輸出通道一個 scale、對稱；輸入和中間值也是 int8
    quantize_static(FILES["teacher"], FILES["int8"], Reader(co),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax,
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False})
    m = onnx.load(FILES["int8"])
    print("int8 檔的初始值型別：", dict(collections.Counter(
        onnx.TensorProto.DataType.Name(i.data_type) + ("[]" if not i.dims else str(list(i.dims))) for i in m.graph.initializer)))
    for f in FILES.values():
        print(f"{os.path.basename(f)}: {os.path.getsize(f):,} bytes")


if __name__ == "__main__":
    main()
