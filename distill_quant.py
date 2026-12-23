"""
期末實驗：同樣 1.9 MB，誰比較強？量化老師 vs 蒸餾學生

老師是 PPO 練好的 ResNet（64 通道、全連接 256，193 萬參數，float32 是 7.7 MB）。
從老師做出兩個一樣大（約 1.94 MB）的模型：
- 量化老師：架構不變，每個權重改用 int8（1 byte）存，每個輸出通道多存一個 float32 的 scale。
- 蒸餾學生：比較小的網路（32 通道、全連接 128，48.6 萬參數），用 float32（4 bytes）存，
  訓練方法是「模仿老師」：老師在每個盤面怎麼出招、覺得局勢多好，學生就學著輸出一樣的東西。

這個檔案提供四樣東西（在 Colab 筆記本裡呼叫）：
1. quantize_int8(net)：做出量化老師。
2. make_student / load_student：學生網路。
3. distill(...)：蒸餾訓練，每 5 分鐘存檔，斷了能接續。
4. match(...)：大量成對對局，統計勝、平、負和「同時死亡」。
"""
from __future__ import annotations

import copy
import csv
import json
import os
import time
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

import snake_duel as sd
from snake_duel import N_ACTIONS, Config, Net, RuleBot, SnakeDuel, choose, masked_logits


# ════════════════════════════════════════════════════════════════════════
# 1. 量化（12/14 第一版：只有權重存成 int8，算的時候還原成小數）
#    板子現在用的是「真的用整數算」的版本，在 int8_bench/prepare.py
# ════════════════════════════════════════════════════════════════════════
def quantize_int8(net: Net):
    """回傳 (量化後的網路, 存檔大小 bytes)。
    每個輸出通道一個 scale：scale = 這個通道最大的 |w| / 127，整數 q = round(w / scale)，範圍 -127～127。
    存檔存 q（int8）和 scale（float32）；算的時候用 q × scale 還原成小數（會有一點誤差，這就是量化的代價）。
    偏差（bias）數量很少，維持 float32。"""
    q = copy.deepcopy(net)
    n_bytes = 0
    with torch.no_grad():
        for name, p in q.named_parameters():
            if name.endswith("weight"):
                dims = tuple(range(1, p.dim()))                     # 第 0 維是輸出通道，其他維一起取最大值
                scale = p.abs().amax(dim=dims, keepdim=True) / 127
                scale[scale == 0] = 1.0
                qi = torch.clamp(torch.round(p / scale), -127, 127)
                p.copy_(qi * scale)                                  # 網路裡放「還原後」的值
                n_bytes += p.numel() * 1 + scale.numel() * 4
            else:
                n_bytes += p.numel() * 4
    return q, n_bytes


def save_int8(net: Net, path: str) -> int:
    """真的存成 int8 檔（給板子用），回傳檔案大小。存的是整數 q、每個通道的 scale、bias。"""
    out = {"cfg": asdict(net.cfg)}
    for name, p in net.named_parameters():
        p = p.detach().float().cpu()
        if name.endswith("weight"):
            dims = tuple(range(1, p.dim()))
            scale = p.abs().amax(dim=dims, keepdim=True) / 127
            scale[scale == 0] = 1.0
            out[name] = torch.clamp(torch.round(p / scale), -127, 127).to(torch.int8)
            out[name + ".scale"] = scale
        else:
            out[name] = p
    torch.save(out, path)
    return os.path.getsize(path)


# ════════════════════════════════════════════════════════════════════════
# 2. 學生網路：同一種 ResNet，但比較小
# ════════════════════════════════════════════════════════════════════════
class SmallNet(Net):
    """通道 64 → 32、全連接 256 → 128，其他（3 個殘差塊、輸入輸出）跟老師一樣。"""

    def __init__(self, cfg: Config, hidden: int = 128):
        super().__init__(cfg)
        c, H, W = cfg.channels, cfg.height, cfg.width
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c * H * W, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, N_ACTIONS)
        self.v = nn.Linear(hidden, 1)


def make_student(teacher_cfg: Config, device) -> SmallNet:
    cfg = Config(**{**asdict(teacher_cfg), "channels": 32})     # 棋盤、規則都跟老師一樣，只改通道數
    net = SmallNet(cfg).to(device)
    net.cfg = cfg
    if device.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    return net


def load_student(path: str, device) -> SmallNet:
    ck = torch.load(path, map_location=device, weights_only=True)
    net = make_student(Config(**ck["cfg"]), device).eval()
    net.load_state_dict(ck["model"])
    return net


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


# ════════════════════════════════════════════════════════════════════════
# 3. 蒸餾：學生模仿老師
# ════════════════════════════════════════════════════════════════════════
def distill(teacher: Net, save_dir: str, minutes: float, n_envs: int = 4096, unroll: int = 16,
            epochs: int = 2, minibatch: int = 16384, lr: float = 1e-3, student_frac: float = 0.5,
            log_sec: float = 60, eval_min: float = 10, eval_games: int = 2048) -> SmallNet:
    """
    每一輪：
    (a) 收集盤面：n_envs 局同時走 unroll 步。每一步、每條蛇丟硬幣決定由學生或老師出招（依機率抽），
        這樣學生也會看到「自己會走到的盤面」，不只看老師會走到的盤面。
        每個盤面都記下老師的答案：出招機率（4 個方向）和局勢判斷（價值）。
    (b) 訓練：學生的出招機率要接近老師（KL 散度），局勢判斷也要接近老師（均方誤差）。
    學習率從 lr 線性降到 lr/10。每 5 分鐘存檔到 save_dir，斷掉重跑會接續。
    """
    dev = next(teacher.parameters()).device
    teacher.eval()
    os.makedirs(save_dir, exist_ok=True)
    ck_path = os.path.join(save_dir, "student_ckpt.pt")
    log_path = os.path.join(save_dir, "distill_log.csv")
    student = make_student(teacher.cfg, dev)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    done_sec, n_samples = 0.0, 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=True)
        student.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        done_sec, n_samples = ck["done_sec"], ck["n_samples"]
        print(f"從存檔接續：已練 {done_sec/60:.1f} 分鐘、{n_samples/1e6:.1f}M 個盤面")
    print(f"學生參數 {n_params(student):,}（float32 {n_params(student)*4/1e6:.2f} MB）｜同時 {n_envs} 局")

    def save():
        torch.save({"cfg": asdict(student.cfg), "model": student.state_dict(), "opt": opt.state_dict(),
                    "done_sec": time.time() - start, "n_samples": n_samples}, ck_path + ".tmp")
        os.replace(ck_path + ".tmp", ck_path)
        torch.save({"cfg": asdict(student.cfg), "model": student.state_dict()}, os.path.join(save_dir, "student.pt"))

    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="", encoding="utf-8")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["minutes", "samples", "kl", "v_mse", "agree", "vs_teacher_win", "vs_teacher_draw",
                      "vs_bot_win", "vs_bot_draw"])
    env = SnakeDuel(n_envs, teacher.cfg, dev)
    total = minutes * 60
    start = time.time() - done_sec
    last_log = last_save = last_eval = time.time()
    while time.time() - start < total:
        # (a) 收集盤面
        O, L, P, V = [], [], [], []
        with torch.no_grad():
            for _ in range(unroll):
                obs = env.observe().flatten(0, 1)                 # [2N, C, H, W]：兩條蛇各自的視角
                legal = env.legal().flatten(0, 1)                 # [2N, 4]
                t_logits, t_v = teacher(obs)
                t_logits = masked_logits(t_logits, legal)
                s_logits = masked_logits(student(obs)[0], legal)
                use_student = torch.rand(obs.shape[0], device=dev) < student_frac
                logits = torch.where(use_student[:, None], s_logits, t_logits)
                a = torch.distributions.Categorical(logits=logits).sample()
                env.step(a.view(n_envs, 2))
                O.append(obs), L.append(legal), P.append(t_logits.softmax(-1)), V.append(t_v)
        O, L, P, V = torch.cat(O), torch.cat(L), torch.cat(P), torch.cat(V)

        # (b) 訓練
        frac = (time.time() - start) / total
        for g in opt.param_groups:
            g["lr"] = lr * (1 - 0.9 * frac)
        for _ in range(epochs):
            perm = torch.randperm(O.shape[0], device=dev)
            for i in range(0, O.shape[0], minibatch):
                idx = perm[i:i + minibatch]
                s_logits, s_v = student(O[idx])
                logp = masked_logits(s_logits, L[idx]).log_softmax(-1)
                p = P[idx]
                kl = (p * (p.clamp_min(1e-8).log() - logp)).sum(-1).mean()   # 不能走的方向 p=0，不影響
                v_mse = F.mse_loss(s_v, V[idx])
                loss = kl + 0.5 * v_mse
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
        n_samples += O.shape[0]

        now = time.time()
        ev = ["", "", "", ""]
        if now - last_eval > eval_min * 60:
            student.eval()
            rt = sd.evaluate(student, teacher, teacher.cfg, dev, eval_games, greedy=True)
            rb = sd.evaluate(student, RuleBot(), teacher.cfg, dev, eval_games, greedy=True)
            student.train()
            ev = [round(rt["win"], 4), round(rt["draw"], 4), round(rb["win"], 4), round(rb["draw"], 4)]
            print(f"  [評估] 學生 vs 老師 勝 {rt['win']:.1%} 平 {rt['draw']:.1%} 負 {rt['loss']:.1%}｜"
                  f"學生 vs 規則 AI 勝 {rb['win']:.1%} 平 {rb['draw']:.1%} 負 {rb['loss']:.1%}", flush=True)
            last_eval = now = time.time()
        if now - last_log > log_sec or ev[0] != "":
            with torch.no_grad():
                k = min(minibatch, O.shape[0])
                agree = (masked_logits(student(O[:k])[0], L[:k]).argmax(-1) == P[:k].argmax(-1)).float().mean()
            m = (now - start) / 60
            print(f"{m:6.1f} 分｜{n_samples/1e6:7.1f}M 個盤面｜KL {kl.item():.4f}｜價值誤差 {v_mse.item():.4f}｜"
                  f"跟老師選同一方向 {agree.item():.1%}｜學習率 {opt.param_groups[0]['lr']:.1e}", flush=True)
            log.writerow([round(m, 2), n_samples, round(kl.item(), 5), round(v_mse.item(), 5),
                          round(agree.item(), 4), *ev])
            logf.flush()
            last_log = now
        if now - last_save > 300:
            save()
            last_save = now
    save()
    logf.close()
    print("蒸餾完成，學生存在", os.path.join(save_dir, "student.pt"))
    return student.eval()


# ════════════════════════════════════════════════════════════════════════
# 4. 大量成對對局
# ════════════════════════════════════════════════════════════════════════
def exact_fp32() -> None:
    """對局時用完整的 float32 計算（關掉 bfloat16 和 TF32），跟板子上的 numpy 一樣精確，
    這樣量化老師的誤差只來自 int8，不會混進其他精度損失。"""
    sd._BF16 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def _play(p0, p1, cfg: Config, device, games: int, seed: int):
    """p0 控制 0 號蛇、p1 控制 1 號蛇，每步選機率最高的方向。回傳從 0 號看的結果和每局步數。"""
    env = SnakeDuel(games, cfg, device, seed=seed)
    result = torch.full((games,), float("nan"), device=device)
    steps = torch.zeros(games, device=device)
    for k in range(cfg.max_steps + 1):
        obs, legal = env.observe(), env.legal()
        a0 = choose(p0, env, obs, legal, 0, True)
        a1 = choose(p1, env, obs, legal, 1, True)
        _, done, info = env.step(torch.stack([a0, a1], 1))
        first = done & torch.isnan(result)
        result = torch.where(first, info["result0"], result)
        steps = torch.where(first, info["steps"].float(), steps)
        if k % 25 == 24 and not bool(torch.isnan(result).any()):
            break
    return result, steps


def play_pairs(a, b, cfg: Config, device, games: int, seed: int) -> dict:
    """games/2 個開局，每個開局打兩次、交換兩邊。回傳 a 的勝平負局數、同時死亡局數、以「一對」為單位的結果。"""
    half = games // 2
    r1, s1 = _play(a, b, cfg, device, half, seed)     # a 是 0 號蛇
    r2, s2 = _play(b, a, cfg, device, half, seed)     # 同一組開局，a 換成 1 號蛇
    r2 = -r2
    r, steps = torch.cat([r1, r2]), torch.cat([s1, s2])
    pair = r1 + r2
    return {"games": int(r.numel()), "win": int((r > 0).sum()), "draw": int((r == 0).sum()),
            "loss": int((r < 0).sum()), "both_dead": int(((r == 0) & (steps < cfg.max_steps)).sum()),
            "pair_win": int((pair > 0).sum()), "pair_split": int((pair == 0).sum()),
            "pair_loss": int((pair < 0).sum())}


def match(a, b, cfg: Config, device, games: int, name: str, log_path: str,
          chunk: int = 65536, seed0: int = 10_000_000) -> dict:
    """打 games 局，每次同時打 chunk 局、換一組開局種子。每打完一批就寫一行到 log_path（jsonl），
    斷掉重跑會跳過已經打完的批次（防止意外：已經打完的結果不會不見）。
    所有對戰組合都用同一串種子，所以開局一模一樣，比較才公平。"""
    done = {}
    if os.path.exists(log_path):
        for line in open(log_path, encoding="utf-8"):
            d = json.loads(line)
            if d["name"] == name:
                done[d["seed"]] = d
    tot = {k: 0 for k in ("games", "win", "draw", "loss", "both_dead", "pair_win", "pair_split", "pair_loss")}
    t0 = time.time()
    for k in range(0, games, chunk):
        seed = seed0 + k
        if seed not in done:
            d = play_pairs(a, b, cfg, device, min(chunk, games - k), seed)
            d.update(name=name, seed=seed, saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            done[seed] = d
        for key in tot:
            tot[key] += done[seed][key]
        n = tot["games"]
        print(f"  {name}：{n:,}/{games:,} 局｜勝 {tot['win']/n:.2%} 平 {tot['draw']/n:.2%} 負 {tot['loss']/n:.2%}"
              f"｜同時死亡 {tot['both_dead']/n:.2%}｜{time.time()-t0:.0f} 秒", flush=True)
    return tot


def summary(tot: dict) -> str:
    n = tot["games"]
    p = tot["win"] / n
    err = 1.96 * (p * (1 - p) / n) ** 0.5
    return (f"{n:,} 局：勝 {tot['win']/n:.2%}（±{err:.2%}）平 {tot['draw']/n:.2%} 負 {tot['loss']/n:.2%}｜"
            f"同時死亡 {tot['both_dead']/n:.2%}｜成對：兩局都贏 {tot['pair_win']/(n/2):.2%}、"
            f"一勝一負或兩平 {tot['pair_split']/(n/2):.2%}、兩局都輸 {tot['pair_loss']/(n/2):.2%}")
