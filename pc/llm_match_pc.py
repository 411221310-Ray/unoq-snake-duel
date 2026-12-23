"""
筆電版大模型對局（不需要板子）：老師模型在筆電上用 numpy 跑（跟板子同一份 snake_core.py），
用 agy（Antigravity CLI，自己登入的訂閱，不需要 API 金鑰）問 Gemini 4 Neon / Claude Opus 5.5 下一步。

跟 llm_bridge.py（板子版）一樣的地方：開局種子（BASE_SEED + 第幾局 // 2，同一個開局打兩次、交換兩邊）、
提示詞（直接用 llm_bridge.PROMPT）、模型每步選機率最高的方向、紀錄格式。所以兩邊的結果可以放在一起比。
不一樣的地方：
- 不經過板子，可以同時打好幾局（--parallel）。
- 每走一步就把這局目前的動作存到 logs/pc_partial/，程式中斷後 --resume 會把動作重播一次、從斷掉的那一步接著打，
  已經花掉的大模型呼叫不會白費。
- 額度用完時，那個對手的所有局停在原地等重置（會寫進事件紀錄），不會改用其他付費管道。
- 每一步記下大模型用了多少 token（題目、思考、回答）和花幾秒；agy 不給思考內容，只給數量。
- 每打完一局讀一次 `agy usage`（週額度、5 小時額度剩幾 %）；週額度低於 --keep-week（預設 20%）就不再開新局，
  留額度給自己平常用。

用法：
    python pc/llm_match_pc.py --weights runs/teacher_best.npz --run gemini:100 --run opus:100 --parallel 2
    python pc/llm_match_pc.py ... --resume          # 中斷後接著打
    python pc/llm_match_pc.py ... --fake            # 測試用：不呼叫大模型，隨便回一個合法方向
紀錄：
    logs/pc_games.jsonl     每局一行（打完才寫）
    logs/pc_events.jsonl    額度用完、重試、錯誤等事件（之後教學、寫報告用）
    logs/pc_partial/*.json  打到一半的局（打完就刪）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "board-app", "python"))
sys.path.insert(0, HERE)
import collections  # noqa: E402
import datetime  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402

import snake_core as sc  # noqa: E402
from llm_bridge import AGY, CLAUDE_SYSTEM, ask_claude, build_prompt, quota_reset_seconds  # noqa: E402

BASE_SEED = 20261120                      # 跟板子 main.py 一樣
NAMES = {"gemini": "Gemini 4 Neon", "opus": "Claude Opus 5.5", "opus56": "Claude Opus 5.6"}
QUOTA_GROUP = {"gemini": "Gemini Models", "opus": "Claude and GPT models", "opus56": "Claude and GPT models"}   # `agy usage` 裡的分組名稱
CLAUDE_ID = {"opus": "claude-opus-5-5", "opus56": "claude-opus-5-6"}      # 走 Claude Code CLI 時用的模型名稱


AGY_AGENT = "snake-player"
# 12/15 實測：agy 每次呼叫會自己附上約 9,500 token 的系統提示和 60 個工具說明（我們的題目只占約 1,000）。
# 自訂一個精簡 agent，excludeDefaultComponents: true → 不帶預設系統提示和工具；系統提示跟 Opus 走 Claude Code 時一樣。
# 用 Claude Sonnet 測：送進去的 token 5,743 → 321（少 94%），回答一樣正確。
AGY_AGENT_MD = f"""---
name: {AGY_AGENT}
description: 文字貪食蛇的玩家，只回答下一步的方向
tools: []
excludeDefaultComponents: true
mainAgent: true
subagent: false
---
{CLAUDE_SYSTEM}
"""


def prepare_agy_workdir(workdir: str) -> None:
    """把精簡 agent 放在 agy 的工作資料夾（暫存資料夾）裡：.agents/agents/snake-player.md。
    只放在暫存資料夾，不會動到學生全域的 agy 設定。"""
    d = os.path.join(workdir, ".agents", "agents")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{AGY_AGENT}.md"), "w", encoding="utf-8") as f:
        f.write(AGY_AGENT_MD)


def ask_agy_stream(model_id: str, prompt: str, timeout: float, workdir: str,
                   agent: str | None = None) -> tuple[str | None, str, float, dict]:
    """跟 llm_bridge.ask_agy 一樣問一步，但用 stream-json 輸出，多拿到「用了多少 token」：
    input_tokens（題目＋agy 自己的系統提示）、thinking_tokens（想了多少）、output_tokens（回答＋思考）。
    注意：agy 不會給思考的內容，只給數量。回傳 (動作或 None, 原始輸出, 毫秒, 用量)。
    agent：給 AGY_AGENT 就用精簡 agent（workdir 要先跑過 prepare_agy_workdir）；None 就是 agy 預設的。"""
    t0 = time.monotonic()
    extra = ["--agent", agent, "--disable-slash-commands"] if agent else []
    try:
        proc = subprocess.run([AGY, "--model", model_id, "--mode", "plan", *extra, "--output-format", "stream-json",
                               "--print-timeout", f"{int(timeout)}s", "-p", prompt], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout + 15, cwd=workdir)
        out, err = proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        out, err = "", "(timeout)"
    ms = (time.monotonic() - t0) * 1000
    text, usage = None, {}
    for line in out.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("event") == "result":
            text = str(d["result"].get("response", ""))
            usage = dict(d["result"].get("usage") or {}, llm_sec=d["result"].get("duration_seconds"))
    raw = text if text is not None else (out + err).strip()
    if not (text or "").strip() and not (text is None and raw):   # 再修（20:5x）：其實有 result 事件，只是 response 是空字串
        # Bug 3（12/14 18:21 實測）：Gemini 5 小時額度用完時，agy 回的 response 是空字串（token 全是 0），
        # 不會有 RESOURCE_EXHAUSTED 字樣。所以輸出是空的時候，去 `agy usage` 看這一組額度是不是 0%，
        # 是的話就換成跟 RESOURCE_EXHAUSTED 一樣的格式，交給同一套「等到重置」的邏輯。
        wait = agy_quota_wait("Gemini Models" if model_id.startswith("gemini") else "Claude and GPT models")
        if wait is not None:
            h, rem = divmod(int(wait), 3600)
            raw = f"RESOURCE_EXHAUSTED (agy 沒有輸出，usage 顯示 0%) Resets in {h}h{rem // 60}m{rem % 60}s"
    if text is None or quota_reset_seconds(raw) is not None:
        return None, raw[-400:], ms, usage
    found = re.findall(r"\b(UP|DOWN|LEFT|RIGHT)\b", text.upper())
    return (found[-1] if found else None), text[-400:], ms, usage


def agy_quota_wait(group: str) -> float | None:
    """`agy usage` 裡這一組（週或 5 小時）有剩 0% 的 → 回傳離重置還有幾秒；都還有剩 → None。"""
    try:
        out = subprocess.run([AGY, "usage"], capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=60).stdout
    except Exception:  # noqa: BLE001
        return None
    waits = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split("\t")]
        if len(parts) >= 4 and parts[0] == group and parts[2] == "0%":
            reset = datetime.datetime.fromisoformat(parts[3].replace("Z", "+00:00"))
            waits.append(max(60.0, (reset - datetime.datetime.now(datetime.timezone.utc)).total_seconds()))
    return max(waits) if waits else None


def agy_usage() -> dict:
    """讀 `agy usage`：{分組: {"week": 剩幾 %, "5h": 剩幾 %}}。讀不到就回傳空 dict（不影響對局）。"""
    try:
        out = subprocess.run([AGY, "usage"], capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=60).stdout
    except Exception:  # noqa: BLE001
        return {}
    res = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2].strip().endswith("%"):
            key = "week" if "Weekly" in parts[1] else "5h"
            res.setdefault(parts[0].strip(), {})[key] = int(parts[2].strip().rstrip("%"))
    return res


def payload(game: sc.Game, side: int, game_id: str, opponent: str) -> dict:
    """跟板子 main.py 的 llm_move() 送出去的內容一模一樣（build_prompt 用它組提示詞）。"""
    o = 1 - side
    return {
        "game_id": game_id, "step": game.t, "model": opponent,
        "board": game.text_board(side),
        "me": {"length": int(game.length[side]), "health": int(game.health[side]),
               "head": game.head[side].tolist(), "dir": sc.ACTION_NAMES[int(game.dir[side])]},
        "opp": {"length": int(game.length[o]), "health": int(game.health[o]),
                "head": game.head[o].tolist(), "dir": sc.ACTION_NAMES[int(game.dir[o])]},
        "legal": [sc.ACTION_NAMES[a] for a in range(4) if game.legal(side)[a]],
        "max_steps": game.max_steps, "max_health": game.max_health,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="老師的 numpy 權重（export_weights.py 轉出來的 .npz）")
    ap.add_argument("--run", action="append", default=[], help="對手:局數，例如 gemini:100，可以給好幾個")
    ap.add_argument("--parallel", type=int, default=2, help="同時打幾局")
    ap.add_argument("--gemini-model", default="gemini-4-neon-high")
    ap.add_argument("--opus-model", default="claude-opus-5-5-high")
    ap.add_argument("--opus-via", choices=["agy", "claude"], default="agy",
                    help="Opus 走 agy（預設）或 Claude Code CLI（claude -p，用自己的 Claude 訂閱，同一個模型、同樣 high）")
    ap.add_argument("--timeout", type=float, default=300, help="每次呼叫大模型最多等幾秒")
    ap.add_argument("--log", default="logs/pc_games.jsonl")
    ap.add_argument("--events", default="logs/pc_events.jsonl")
    ap.add_argument("--partial", default="logs/pc_partial")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fake", action="store_true", help="測試用：不呼叫大模型")
    ap.add_argument("--fake-quota-at", type=int, default=-1, help="測試用：假裝第幾次呼叫時額度用完（等 5 秒）")
    ap.add_argument("--agy-agent", choices=["minimal", "default"], default="minimal",
                    help="走 agy 的對手用哪種 agent：minimal＝精簡（省 token，12/15 起）、default＝agy 預設（12/15 前的局）")
    ap.add_argument("--keep-week", type=int, default=20,
                    help="額度保留線：某個對手的「週額度剩餘 %%」低於這個數字，就不再開新局（留給自己平常用）")
    args = ap.parse_args()

    net = sc.PolicyNet(args.weights)
    cfg = {k: int(net.cfg[k]) for k in ("height", "width", "start_len", "max_steps", "max_health", "n_food")}
    w_md5 = hashlib.md5(open(args.weights, "rb").read()).hexdigest()
    models = {"gemini": args.gemini_model, "opus": args.opus_model}
    if args.opus_via == "claude":
        models["opus"] = "claude-code:claude-opus-5-5:high"   # 紀錄裡標明走 Claude Code CLI
    models["opus56"] = "claude-code:claude-opus-5-6:high"     # Opus 5.6 一律走 Claude Code CLI
    via_claude = {"opus56"} | ({"opus"} if args.opus_via == "claude" else set())   # 哪些對手走 Claude Code CLI
    workdir = tempfile.mkdtemp(prefix="snake-llm-")          # 讓 agy 在空資料夾跑，不會讀到專案檔案
    agy_agent = AGY_AGENT if args.agy_agent == "minimal" else None
    if agy_agent:
        prepare_agy_workdir(workdir)
    for p in (args.log, args.events):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    os.makedirs(args.partial, exist_ok=True)

    lock = threading.Lock()
    cooldown_until = {k: 0.0 for k in models}                 # 額度用完 → 這個時間以前不呼叫
    n_calls = {"total": 0}

    def log(msg):
        print(time.strftime("%H:%M:%S ") + msg, flush=True)

    def event(kind: str, **kw):
        with lock:
            with open(args.events, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": kind, **kw},
                                   ensure_ascii=False) + "\n")

    # ── 要打的局：(對手, 第幾局)；打過的有效局跳過 ──────────────────────
    want = {}
    for spec in args.run:
        opp, _, n = spec.partition(":")
        assert opp in models, f"不認識的對手 {opp}"
        want[opp] = int(n or 2)
    done = set()
    if args.resume and os.path.exists(args.log):
        for line in open(args.log, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("valid") and r.get("weights_md5") == w_md5:
                    done.add((r["opponent"], r["index"]))
    jobs = [(opp, i) for i in range(max(want.values(), default=0)) for opp in want
            if i < want[opp] and (opp, i) not in done]        # 兩個對手交錯排，兩邊都會有進度
    log(f"老師權重 {args.weights}（md5 {w_md5[:8]}）｜要打 {len(jobs)} 局（已完成 {len(done)} 局）｜同時 {args.parallel} 局")
    queue = list(jobs)
    quota = {"now": {} if args.fake else agy_usage()}         # 最新一次讀到的額度剩餘 %
    log(f"額度剩餘：{quota['now']}｜保留線：週額度剩 {args.keep_week}% 就不再開新局")

    def below_floor(opp: str) -> bool:
        if opp in via_claude:
            return False                                      # Claude 訂閱的額度 agy 讀不到，由人看 app 的用量卡控制
        g = quota["now"].get(QUOTA_GROUP[opp], {})
        return "week" in g and g["week"] <= args.keep_week

    def ask(opp: str, p: dict) -> tuple[str | None, str, float, int, dict]:
        """問大模型一步。回傳 (動作, 原始輸出, 毫秒, 重試次數, token 用量)。額度用完就在這裡等到重置。"""
        raw_all, ms_all, tries = "", 0.0, 0
        while True:
            if os.path.exists(f"logs/PAUSE_{opp}"):          # 暫停檔：額度快到學生設的上限時，由人（或 Claude）建立
                time.sleep(60)
                continue
            wait = cooldown_until[opp] - time.time()
            if wait > 0:
                time.sleep(min(wait, 60))                     # 額度還沒恢復：分段睡，方便 Ctrl+C
                continue
            with lock:
                n_calls["total"] += 1
                k = n_calls["total"]
            if args.fake:
                time.sleep(random.uniform(0.05, 0.2))
                if k == args.fake_quota_at:
                    move, raw, ms, usage = None, "RESOURCE_EXHAUSTED Resets in 0h0m5s (fake)", 100.0, {}
                else:
                    move, raw, ms, usage = random.choice(p["legal"]), "(fake)", 100.0, {"fake": True}
            elif opp in via_claude:
                move, raw, ms = ask_claude(CLAUDE_ID[opp], build_prompt(p), args.timeout, workdir, "high")
                m = re.search(r"\[tokens in (\d+) out (\d+)\]", raw)
                usage = {"input_tokens": int(m.group(1)), "output_tokens": int(m.group(2))} if m else {}
            else:
                move, raw, ms, usage = ask_agy_stream(models[opp], build_prompt(p), args.timeout, workdir, agy_agent)
            raw_all, ms_all = (raw_all + " | " if raw_all else "") + raw[-200:], ms_all + ms
            if move is not None:
                return move, raw_all[-400:], ms_all, tries, usage
            reset = quota_reset_seconds(raw)
            if reset is not None:
                with lock:
                    first = cooldown_until[opp] < time.time()      # 同時打好幾局：只有第一個發現的人記錄
                    if first:
                        cooldown_until[opp] = time.time() + reset + (1 if args.fake else 60)   # 多等 1 分鐘保險
                if first:   # event() 自己會拿 lock，所以要放在 with lock 外面（放裡面會自己等自己，整個程式卡死）
                    log(f"{opp} 額度用完（累計第 {k} 次呼叫），{reset / 60:.0f} 分鐘後重置；這個對手的局都停在原地等")
                    event("quota_exhausted", opponent=opp, call_no=k, reset_sec=reset, raw=raw[-200:])
                continue
            tries += 1                                        # 其他錯誤（逾時、網路）：等一下再試，最多 5 次
            event("llm_error", opponent=opp, step=p["step"], game_id=p["game_id"], tries=tries, raw=raw[-200:])
            if tries >= 5:
                return None, raw_all[-400:], ms_all, tries, usage
            time.sleep((10, 30, 60, 120)[tries - 1])

    def play(opp: str, idx: int) -> None:
        seed = BASE_SEED + idx // 2
        model_side = idx % 2                                  # 同一個開局打兩次，第二次交換左右
        opp_side = 1 - model_side
        game = sc.Game(seed=seed, **cfg)
        part_path = os.path.join(args.partial, f"{opp}_{idx:03d}.json")
        record = None
        if os.path.exists(part_path):                         # 上次打到一半：把動作重播一次，回到斷掉的那一步
            record = json.load(open(part_path, encoding="utf-8"))
            for st in record["steps"]:
                game.step(*st["a"])
            log(f"[接續] {opp} 第 {idx + 1} 局：重播 {len(record['steps'])} 步，從第 {game.t} 步接著打")
            event("resume_partial", opponent=opp, index=idx, steps=len(record["steps"]))
        if record is None or record.get("weights_md5") != w_md5:
            game = sc.Game(seed=seed, **cfg)
            names = ["", ""]
            names[model_side], names[opp_side] = "老師模型", NAMES[opp]
            record = {"game_id": f"pc-{opp}-{idx:03d}-{int(time.time())}", "source": "pc", "opponent": opp,
                      "seed": seed, "model_side": model_side, "index": idx, "names": names, "cfg": cfg,
                      "weights": os.path.basename(args.weights), "weights_md5": w_md5, "llm_model": models[opp],
                      "steps": [], "llm_calls": []}
        uses_agy = opp not in via_claude
        if uses_agy:   # 記下用哪種 agent；12/15 前存的半局沒有這欄＝預設 agent，接著打就記成「從第幾步換成精簡」
            cur = record.get("agy_agent") or ("default" if record["steps"] else args.agy_agent)
            if cur.split("→")[-1].split("@")[0] != args.agy_agent:      # 最後用的跟這次不一樣才加一段
                cur = f"{cur}→{args.agy_agent}@step{len(record['steps'])}"
            record["agy_agent"] = cur
        while True:
            t0 = time.perf_counter()
            a_model, prob, value = net.act(game, model_side, greedy=True)
            model_ms = (time.perf_counter() - t0) * 1000
            p = payload(game, opp_side, record["game_id"], opp)
            move, raw, ms, tries, usage = ask(opp, p)
            timeout = move not in sc.ACTION_NAMES
            a_opp = int(game.dir[opp_side]) if timeout else sc.ACTION_NAMES.index(move)   # 沒回答 → 直走（跟板子一樣）
            acts = [0, 0]
            acts[model_side], acts[opp_side] = a_model, a_opp
            r = game.step(*acts)
            record["steps"].append({"a": acts, "model_ms": round(model_ms, 2), "opp_ms": round(ms, 1),
                                    "value": round(float(value), 3), "prob": [round(float(x), 3) for x in prob],
                                    "timeout": timeout, "raw": raw[-200:], "llm_ms": round(ms), "tries": tries,
                                    "usage": usage})
            record["llm_calls"].append({"step": p["step"], "move": move, "ms": round(ms), "raw": raw[-200:],
                                        "model": models[opp]})
            if r["done"]:
                break
            tmp = part_path + ".tmp"                          # 每一步都存：先寫暫存檔再改名，存到一半斷電也不會壞
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False)
            os.replace(tmp, part_path)
        res = r["result0"] if model_side == 0 else -r["result0"]
        bad = sum(st["timeout"] for st in record["steps"])
        if not args.fake:
            quota["now"] = agy_usage()                        # 每打完一局記一次額度，之後算得出「一局花多少 %」
        record.update({"result_model": res, "cause": r["cause"], "timeout": r["timeout"],
                       "final_length": game.length.tolist(), "steps_played": game.t,
                       "quota_after": quota["now"],
                       "valid": bad == 0, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        with lock:
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if os.path.exists(part_path):
            os.remove(part_path)
        word = "贏" if res > 0 else "輸" if res < 0 else "平"
        avg = sum(st["llm_ms"] for st in record["steps"]) / max(len(record["steps"]), 1) / 1000
        log(f"[一局結束] 老師 vs {NAMES[opp]} 第 {idx + 1} 局：老師{word}（{game.t} 步，長度 {game.length.tolist()}，"
            f"原因 {r['cause']}，大模型平均 {avg:.1f} 秒/步）" + ("" if bad == 0 else f"  ← 作廢（{bad} 步沒回答）")
            + f"｜額度剩餘 {quota['now'].get(QUOTA_GROUP[opp], {})}")

    active = collections.Counter()                         # 每一家現在占了幾個位置

    def worker():
        while True:
            with lock:
                dropped = sorted({j[0] for j in queue if below_floor(j[0])})
                queue[:] = [j for j in queue if not below_floor(j[0])]   # 低於保留線的對手：剩下的局不打了
                # Bug 4：同時 3 局時，3 個位置可能全被 Gemini 的局占走，Gemini 等額度時 Opus 就沒人打。
                # → 還有別家要打的時候，同一家最多占 (parallel - 1) 個位置。
                cap = args.parallel - (len({j[0] for j in queue} | {o for o, n in active.items() if n}) > 1)
                ready = [j for j in queue if time.time() >= cooldown_until[j[0]] and active[j[0]] < cap]
                ok = [j for j in queue if active[j[0]] < cap]
                job = (ready or ok or [None])[0]               # 先挑額度還在的對手；都沒額度就排隊等
                if job:
                    queue.remove(job)
                    active[job[0]] += 1
                left = len(queue)
            for opp in dropped:                               # 寫紀錄要在 with lock 外面（見 Bug 1）
                log(f"{opp} 的週額度剩 {quota['now'][QUOTA_GROUP[opp]]['week']}%，低於保留線 {args.keep_week}%，不再開新局")
                event("quota_floor", opponent=opp, usage=quota["now"])
            if job is None:
                if left == 0:
                    return
                time.sleep(5)                                 # 還有局，但那一家的位置滿了：等別局打完
                continue
            try:
                play(*job)
            except Exception as e:  # noqa: BLE001 - 一局出錯不影響其他局；打到一半的動作還在 partial，下次接續
                log(f"[錯誤] {job}：{e!r}")
                event("crash", opponent=job[0], index=job[1], error=repr(e))
            finally:
                with lock:
                    active[job[0]] -= 1

    if os.name == "nt":                                       # 跑的期間不讓 Windows 自動睡眠（程式結束就取消）
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    event("start", jobs=len(jobs), parallel=args.parallel, weights=args.weights, weights_md5=w_md5, fake=args.fake)
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.parallel)]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
        log("全部打完")
        event("finish", calls=n_calls["total"])
    except KeyboardInterrupt:
        log("中斷：打到一半的局已存在 partial，下次加 --resume 接著打")
        event("interrupt", calls=n_calls["total"])


if __name__ == "__main__":
    main()
