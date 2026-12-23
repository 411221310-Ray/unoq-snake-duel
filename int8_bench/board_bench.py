"""
板子上執行（資料夾 /home/arduino/int8_bench，用裡面的 venv）：

    venv/bin/python board_bench.py ops            # 確認 int8 老師真的用整數運算子
    venv/bin/python board_bench.py agree          # 出招一致率（4 個行程分工）
    venv/bin/python board_bench.py time           # 推論時間（交錯測，App 不能正在對戰）

time 會為每一小段開一個新行程：執行緒數要在載入前決定，而且上一個模型的執行緒不會干擾下一個。
"""
from __future__ import annotations

import collections
import glob
import json
import os
import random
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
ORT_MODELS = {"ort_teacher_fp32": "teacher_fp32.onnx", "ort_teacher_int8": "teacher_int8.onnx",
              "ort_student_fp32": "student.onnx"}


def session(path, threads, **kw):
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for k, v in kw.items():
        setattr(so, k, v)
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def ops():
    """profiling 記錄的是「實際執行」的運算子、它吃的資料型別和花的時間。"""
    import numpy as np
    obs = np.load("boards.npz")["obs"][:50]
    for name, path in ORT_MODELS.items():
        s = session(path, 1, enable_profiling=True, profile_file_prefix="prof_" + name)
        for o in obs:
            s.run(None, {"obs": o[None]})
        prof = s.end_profiling()
        n, us, types = collections.Counter(), collections.Counter(), {}
        for e in json.load(open(prof)):
            a = e.get("args", {})
            if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
                op = a["op_name"]
                n[op] += 1
                us[op] += e["dur"]
                types[op] = [next(iter(t)) for t in a.get("input_type_shape", [])]
        total = sum(us.values())
        print(f"\n{name}（每次推論）")
        for op, t in us.most_common():
            print(f"  {op:20s} {n[op]/len(obs):4.0f} 個  {t/len(obs)/1000:7.3f} ms  {t/total:6.1%}  輸入型別 {types[op]}")
        os.remove(prof)


def agree_part(i, k):
    import numpy as np
    obs = np.load("boards.npz")["obs"][i::k]
    out = {}
    for name, path in ORT_MODELS.items():
        s = session(path, 1)
        out[name] = np.concatenate([s.run(["logits"], {"obs": o[None]})[0] for o in obs])
    np.savez(f"agree_{i}.npz", **out)


def agree(k=4):
    import numpy as np
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    ps = [subprocess.Popen([sys.executable, __file__, "agree_part", str(i), str(k)], env=env) for i in range(k)]
    assert all(p.wait() == 0 for p in ps)
    b = np.load("boards.npz")
    legal, n = b["legal"], len(b["legal"])
    parts = [np.load(f"agree_{i}.npz") for i in range(k)]
    lg = {}
    for name in parts[0].files:
        a = np.empty((n, 4), np.float32)
        for i, q in enumerate(parts):
            a[i::k] = q[name]
        lg[name] = np.where(legal, a, -1e9)
    lg["torch_teacher"] = np.where(legal, b["torch_teacher"], -1e9)
    lg["torch_weight_only"] = np.where(legal, b["torch_weight_only"], -1e9)
    ref = lg["ort_teacher_fp32"]
    ra = ref.argmax(1)
    prob = np.exp(ref - ref.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    sure = prob.max(1) >= 0.9
    print(f"{n} 個盤面，基準 = 板上 ONNX Runtime 的 float32 老師；其中 {sure.mean():.1%} 老師有九成以上把握")
    res = {"n": n, "sure": int(sure.sum())}
    for name, l in lg.items():
        same = l.argmax(1) == ra
        p, z = same.mean(), 1.96                            # Wilson 95% 信賴區間
        c, h = (p + z*z/2/n) / (1 + z*z/n), z * (p*(1-p)/n + z*z/4/n/n) ** .5 / (1 + z*z/n)
        res[name] = {"agree": float(p), "lo": float(c-h), "hi": float(c+h), "agree_sure": float(same[sure].mean()),
                     "diff": int((~same).sum()), "diff_sure": int((~same & sure).sum())}
        print(f"  {name:20s} 同方向 {p:.2%}（95% 信賴區間 {c-h:.2%}～{c+h:.2%}）不同 {int((~same).sum())} 個"
              f"｜老師有把握的盤面 {same[sure].mean():.2%}")
    json.dump(res, open("agree.json", "w"), indent=1)
    for f in glob.glob("agree_[0-9].npz"):
        os.remove(f)


def time_block(name, threads, reps, warm, offset):
    import numpy as np
    obs = np.load("time_boards.npy")
    s = session(ORT_MODELS[name], threads)
    f = lambda o: s.run(None, {"obs": o[None]})             # noqa: E731
    for i in range(warm):
        f(obs[i % len(obs)])
    ts = []
    for i in range(reps):
        o = obs[(offset + i) % len(obs)]
        t = time.perf_counter()
        f(o)
        ts.append((time.perf_counter() - t) * 1000)
    print(json.dumps(ts))


def temp():
    v = [int(open(f).read()) for f in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    return max(v) / 1000 if v else float("nan")


def timing(rounds=4, reps=60, warm=20):
    import numpy as np
    if not os.path.exists("time_boards.npy"):
        np.save("time_boards.npy", np.load("boards.npz")["obs"][:rounds * reps])
    jobs = [(m, t) for m in ORT_MODELS for t in (1, os.cpu_count())]
    data = {f"{m}|{t}": [] for m, t in jobs}
    print(f"開始：負載 {os.getloadavg()}，最高溫 {temp():.0f}°C")
    rng, t0 = random.Random(0), time.time()
    for r in range(rounds):
        rng.shuffle(jobs)                                   # 每輪順序都打亂
        for m, t in jobs:
            out = subprocess.run([sys.executable, __file__, "time_block", m, str(t), str(reps), str(warm), str(r * reps)],
                                 capture_output=True, text=True, check=True).stdout
            data[f"{m}|{t}"].append(json.loads(out))
    print(f"結束：{time.time()-t0:.0f} 秒，最高溫 {temp():.0f}°C；每種 {rounds} 輪 × {reps} 次，每輪先暖機 {warm} 次")
    for key, blocks in data.items():
        a = sorted(x for b in blocks for x in b)
        med = [st.median(b) for b in blocks]
        print(f"  {key:22s} 中位數 {st.median(a):6.2f}  平均 {st.mean(a):6.2f}  p95 {a[int(len(a)*.95)]:6.2f} ms"
              f"｜各輪中位數 {min(med):.2f}～{max(med):.2f}")
    json.dump(data, open("time.json", "w"))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "time_block":
        time_block(a[0], *map(int, a[1:]))
    elif cmd == "agree_part":
        agree_part(*map(int, a))
    else:
        {"ops": ops, "agree": agree, "time": timing}[cmd]()
