"""int8 推論版的量化老師：在 GPU 上照 teacher_int8.onnx 的算法算，拿來打大量成對對局。

板子上用 ONNX Runtime 跑 teacher_int8.onnx，一次算一個盤面；要打一百萬局太慢。
這裡把同一個檔案的每一步（四捨五入成 8 位元整數、限制在 -128～127）用 PyTorch 在 GPU 上照做，
一次算幾萬個盤面。先用 check 確認兩邊選的方向一樣，再打對局。

    python int8_match.py check                    # 跟 ONNX Runtime 比對 1 萬個盤面
    python int8_match.py play 1048576 131072      # 主要對戰局數、其他對戰局數
"""
from __future__ import annotations

import json
import sys

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from torch import nn

import distill_quant as dq
import snake_duel as sd

ONNX_PATH = "board-app/python/teacher_int8.onnx"
LOG_PATH = "results/int8_matches.jsonl"
OUT_PATH = "results/int8_final_results.json"


class Int8Net(nn.Module):
    """照 ONNX 檔的順序一步一步算。Q＝換成 8 位元整數，DQ＝乘回比例。"""

    def __init__(self, path: str, device):
        super().__init__()
        g = onnx.load(path).graph
        # 檔案裡存的數字：int8 權重、比例（scale）、零點（zero_point）
        self.c = {i.name: torch.tensor(numpy_helper.to_array(i), device=device) for i in g.initializer}
        self.nodes = []
        for n in g.node:
            if n.op_type == "Constant":
                continue
            if n.op_type == "DequantizeLinear" and n.input[0] in self.c:      # 權重：先還原好，不用每次重算
                w, s, z = (self.c[k] for k in n.input)
                if s.ndim == 1 and s.numel() > 1:                             # 每個輸出通道一個比例
                    s, z = (v.view(-1, *[1] * (w.ndim - 1)) for v in (s, z))
                self.c[n.output[0]] = (w.float() - z.float()) * s
            else:
                self.nodes.append((n.op_type, list(n.input), n.output[0]))
        made = {o for _, _, o in self.nodes}                                  # 每個中間值最後一次在哪一步用到
        last = {name: k for k, (_, inputs, _) in enumerate(self.nodes) for name in inputs if name in made}
        self.free = [[name for name, j in last.items() if j == k] for k in range(len(self.nodes))]

    @torch.no_grad()
    def forward(self, obs):
        v = {**self.c, "obs": obs.float()}
        for k, (op, i, o) in enumerate(self.nodes):
            x = v[i[0]]
            if op == "QuantizeLinear":        # 除以比例 → 四捨五入 → 加零點 → 限制在 int8 範圍
                v[o] = (torch.round(x / v[i[1]]) + v[i[2]]).clamp(-128, 127)
            elif op == "DequantizeLinear":    # 減零點 → 乘比例
                v[o] = (x - v[i[2]]) * v[i[1]]
            elif op == "Conv":
                v[o] = F.conv2d(x, v[i[1]], v[i[2]], padding=1)
            elif op == "Gemm":                # 全連接層
                v[o] = F.linear(x, v[i[1]], v[i[2]])
            elif op == "Add":                 # 殘差塊的相加
                v[o] = x + v[i[1]]
            elif op == "Flatten":
                v[o] = x.flatten(1)
            elif op == "Squeeze":
                v[o] = x.squeeze(-1)
            else:                             # Cast：型別轉換，數值不變
                assert op == "Cast", op
                v[o] = x
            for name in self.free[k]:         # 後面用不到的中間值就丟掉，省顯示卡記憶體
                del v[name]
        return v["logits"], v["value"]


def load(device):
    ck = torch.load("models/teacher_best.pt", map_location=device, weights_only=True)
    teacher = sd.make_net(sd.Config(**ck["cfg"]), device).eval()
    teacher.load_state_dict(ck["model"])
    student = dq.load_student("models/student.pt", device).eval()
    return teacher, Int8Net(ONNX_PATH, device), student


def check(device, boards: str = "int8_bench/out/boards.npz") -> None:
    import onnxruntime as ort
    dq.exact_fp32()                    # 關掉 GPU 的低精度模式，不然四捨五入會跟板子不一樣
    z = np.load(boards)
    obs, legal = z["obs"].astype(np.float32), z["legal"]
    s = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    a = np.concatenate([s.run(["logits"], {"obs": o[None]})[0] for o in obs])
    _, net, _ = load(device)
    b = net(torch.from_numpy(obs).to(device))[0].cpu().numpy()
    pick = lambda l: np.where(legal, l, -1e9).argmax(1)              # noqa: E731
    print(f"{len(obs)} 個盤面：GPU 版和 ONNX Runtime 選同一方向 {(pick(a) == pick(b)).mean():.2%}，"
          f"logits 完全相同 {(np.abs(a - b).max(1) < 1e-4).mean():.2%}，最大差 {np.abs(a - b).max():.3f}")
    print(f"和 float32 老師選同一方向：ONNX Runtime {(pick(a) == pick(z['torch_teacher'])).mean():.2%}、"
          f"GPU 版 {(pick(b) == pick(z['torch_teacher'])).mean():.2%}")


@torch.no_grad()
def play_live(p0, p1, cfg, device, games: int, seed: int, batch: int = 8192):
    """跟 distill_quant._play 一樣，但只算「還沒打完」的局，快好幾倍。
    開局和食物的隨機數每步都抽固定的數量，所以跳過打完的局不會影響其他局，結果不變。"""
    env = sd.SnakeDuel(games, cfg, device, seed=seed)
    result = torch.full((games,), float("nan"), device=device)
    steps = torch.zeros(games, device=device)
    for _ in range(cfg.max_steps + 1):
        live = torch.isnan(result).nonzero().squeeze(1)              # 還沒打完的是哪幾局
        if len(live) == 0:
            break
        obs, legal = env.observe(), env.legal()
        acts = legal.float().argmax(-1)                              # 打完的局隨便走一個合法方向
        for s, p in enumerate((p0, p1)):
            if isinstance(p, nn.Module):
                for i in live.split(batch):                          # 分批算，顯示卡記憶體才夠
                    acts[i, s] = sd.masked_logits(p(obs[i, s])[0], legal[i, s]).argmax(-1)
            else:
                acts[:, s] = p.act(env, s)                           # 規則 AI
        _, done, info = env.step(acts)
        first = done & torch.isnan(result)
        result = torch.where(first, info["result0"], result)
        steps = torch.where(first, info["steps"].float(), steps)
    return result, steps


def play(device, main_games: int, other_games: int, chunk: int = 65536) -> None:
    dq.exact_fp32()
    dq._play = play_live                                             # 換成比較快的版本
    teacher, int8, student = load(device)
    cfg, out = teacher.cfg, {}
    for name, a, b, n in (("量化老師 vs 蒸餾學生", int8, student, main_games),
                          ("原版老師 vs 量化老師", teacher, int8, other_games),
                          ("量化老師 vs 規則 AI", int8, sd.RuleBot(), other_games)):
        out[name] = dq.match(a, b, cfg, device, n, name, LOG_PATH, chunk=chunk)
        print(name, dq.summary(out[name]), flush=True)
        json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if sys.argv[1] == "check":
        check(dev)
    else:
        play(dev, int(sys.argv[2]), int(sys.argv[3]))
