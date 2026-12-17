"""大模型互打：Gemini 4 Neon（high，走 agy）vs Claude Opus 5.5（high，走 Claude Code），在筆電上跑，不需要板子。

    python pc/llm_duel_pc.py --games 10              # 打 10 局（5 個開局 × 換邊）
    python pc/llm_duel_pc.py --games 10 --resume     # 中斷後接著打
    python pc/llm_duel_pc.py --games 4 --fake        # 測試：不呼叫大模型

跟 llm_match_pc.py（老師 vs 大模型）的差別：
- 兩邊都是大模型，每一步同時問兩家（兩個執行緒），等兩家都回答才走下一步。
- 提示詞的最後一句改成「先用 2～3 句說明判斷，最後一行寫方向」：兩家都拿不到真正的思考內容
  （agy、Claude Code 都只給思考的 token 數），所以請它們自己寫理由。兩邊條件一樣，比賽仍然公平；
  但寫出來的理由是模型「自己的說明」，不一定等於它內部真正的計算。
- 開局跟老師對局一樣（BASE_SEED + 第幾局 // 2），同一個開局打兩次、第二次交換左右。
- 每一步都存 partial（打一半被停掉，下次 --resume 重播已記錄的動作接著打）。
- 額度用完（Gemini 的 RESOURCE_EXHAUSTED，或 Claude 訂閱的 limit）就停在原地等重置。
"""
import argparse
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "board-app", "python"))

import snake_core as sc  # noqa: E402
from llm_bridge import ask_claude, build_prompt, quota_reset_seconds  # noqa: E402
from llm_match_pc import AGY_AGENT, BASE_SEED, agy_usage, ask_agy_stream, payload, prepare_agy_workdir  # noqa: E402

CFG = {"height": 8, "width": 13, "start_len": 3, "max_steps": 300, "max_health": 40, "n_food": 1}   # 跟老師的設定一樣
ONLY_WORD = "只回答一個英文單字：UP、DOWN、LEFT 或 RIGHT，不要其他文字。"
WITH_REASON = ("先用 2～3 句中文說明你這一步的判斷（看到什麼危險、想往哪裡去），"
               "最後一行只寫一個英文單字：UP、DOWN、LEFT 或 RIGHT。")
NAMES = {"gemini": "Gemini 4 Neon", "opus": "Claude Opus 5.5"}


def reason_prompt(p: dict) -> str:
    s = build_prompt(p)
    assert s.endswith(ONLY_WORD), "llm_bridge 的提示詞改過了，這裡要跟著改"
    return s[: -len(ONLY_WORD)] + WITH_REASON


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--gemini-model", default="gemini-4-neon-high")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--log", default="logs/duel_games.jsonl")
    ap.add_argument("--events", default="logs/duel_events.jsonl")
    ap.add_argument("--partial", default="logs/duel_partial")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--agy-agent", choices=["minimal", "default"], default="minimal",
                    help="Gemini（走 agy）用哪種 agent：minimal＝精簡（省 token，12/15 起）、default＝agy 預設")
    args = ap.parse_args()
    for p in (args.log, args.events):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    os.makedirs(args.partial, exist_ok=True)
    models = {"gemini": args.gemini_model, "opus": "claude-code:claude-opus-5-5:high"}
    workdir = tempfile.mkdtemp(prefix="snake-duel-")
    agy_agent = AGY_AGENT if args.agy_agent == "minimal" else None
    if agy_agent:
        prepare_agy_workdir(workdir)
    lock = threading.Lock()

    def log(msg):
        print(time.strftime("%H:%M:%S ") + msg, flush=True)

    def event(kind, **kw):
        with lock:
            with open(args.events, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": kind, **kw},
                                   ensure_ascii=False) + "\n")

    def ask(who: str, p: dict) -> dict:
        """問一家一步；額度用完就睡到重置，其他錯誤最多重試 5 次。回傳這一步的紀錄。"""
        tries, texts, ms_all = 0, [], 0.0
        while True:
            if os.path.exists(f"logs/PAUSE_{who}"):          # 暫停檔（見 llm_match_pc.py）
                time.sleep(60)
                continue
            if args.fake:
                time.sleep(random.uniform(0.05, 0.2))
                mv = random.choice(p["legal"])
                move, text, ms, usage = mv, f"（假的理由）往 {mv} 比較安全。\n{mv}", 100.0, {"fake": True}
            elif who == "opus":
                move, text, ms = ask_claude("claude-opus-5-5", reason_prompt(p), args.timeout, workdir, "high")
                m = re.search(r"\[tokens in (\d+) out (\d+)\]", text)
                usage = {"input_tokens": int(m.group(1)), "output_tokens": int(m.group(2))} if m else {}
            else:
                move, text, ms, usage = ask_agy_stream(models["gemini"], reason_prompt(p), args.timeout, workdir,
                                                       agy_agent)
            texts.append(text)
            ms_all += ms
            if move is not None:
                return {"move": move, "text": text, "ms": round(ms_all), "tries": tries, "usage": usage}
            reset = quota_reset_seconds(text)
            if reset is not None:
                log(f"{who} 額度用完，{reset / 60:.0f} 分鐘後重置；這一局停在原地等")
                event("quota_exhausted", who=who, reset_sec=reset, raw=text[-200:])
                end = time.time() + reset + 60
                while time.time() < end:
                    time.sleep(min(60, end - time.time()))
                continue
            tries += 1
            event("llm_error", who=who, step=p["step"], tries=tries, raw=text[-200:])
            if tries >= 5:
                return {"move": None, "text": " | ".join(t[-150:] for t in texts), "ms": round(ms_all),
                        "tries": tries, "usage": usage}
            time.sleep((10, 30, 60, 120)[tries - 1])

    done = set()
    if args.resume and os.path.exists(args.log):
        for line in open(args.log, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("valid"):
                    done.add(r["index"])
    todo = [i for i in range(args.games) if i not in done]
    log(f"Gemini vs Opus：要打 {len(todo)} 局（已完成 {len(done)} 局）｜額度 {{}}" if args.fake else
        f"Gemini vs Opus：要打 {len(todo)} 局（已完成 {len(done)} 局）｜額度 {agy_usage()}")
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    event("start", games=args.games, todo=todo, fake=args.fake)
    pool = ThreadPoolExecutor(2)

    for idx in todo:
        seed = BASE_SEED + idx // 2
        g_side = idx % 2                                      # Gemini 在哪一邊；同一個開局第二次交換
        side_of = {"gemini": g_side, "opus": 1 - g_side}
        game = sc.Game(seed=seed, **CFG)
        part = os.path.join(args.partial, f"duel_{idx:03d}.json")
        if os.path.exists(part):
            rec = json.load(open(part, encoding="utf-8"))
            for st in rec["steps"]:
                game.step(*st["a"])
            log(f"[接續] 第 {idx + 1} 局：重播 {len(rec['steps'])} 步")
            event("resume_partial", index=idx, steps=len(rec["steps"]))
        else:
            rec = {"game_id": f"duel-{idx:03d}-{int(time.time())}", "index": idx, "seed": seed, "cfg": CFG,
                   "gemini_side": g_side, "models": models, "prompt": "reason", "steps": []}
        # 記下 Gemini 用哪種 agent；12/15 前存的半局沒有這欄＝預設 agent，接著打就記成「從第幾步換成精簡」
        cur = rec.get("agy_agent") or ("default" if rec["steps"] else args.agy_agent)
        if cur.split("→")[-1].split("@")[0] != args.agy_agent:
            cur = f"{cur}→{args.agy_agent}@step{len(rec['steps'])}"
        rec["agy_agent"] = cur
        while True:
            futs = {who: pool.submit(ask, who, payload(game, side_of[who], rec["game_id"], who))
                    for who in ("gemini", "opus")}
            ans = {who: f.result() for who, f in futs.items()}
            acts = [0, 0]
            for who, a in ans.items():
                s = side_of[who]
                a["timeout"] = a["move"] not in sc.ACTION_NAMES
                acts[s] = int(game.dir[s]) if a["timeout"] else sc.ACTION_NAMES.index(a["move"])  # 沒回答 → 直走
            t = game.t
            r = game.step(*acts)
            rec["steps"].append({"t": t, "a": acts, **ans})
            if r["done"]:
                break
            with open(part + ".tmp", "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False)
            os.replace(part + ".tmp", part)
        res_g = r["result0"] if g_side == 0 else -r["result0"]
        bad = sum(st[w]["timeout"] for st in rec["steps"] for w in ("gemini", "opus"))
        rec.update({"result_gemini": res_g, "cause": r["cause"], "final_length": game.length.tolist(),
                    "steps_played": game.t, "valid": bad == 0, "quota_after": {} if args.fake else agy_usage(),
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if os.path.exists(part):
            os.remove(part)
        word = "Gemini 贏" if res_g > 0 else "Opus 贏" if res_g < 0 else "平手"
        log(f"[一局結束] 第 {idx + 1} 局：{word}（{game.t} 步，長度 {game.length.tolist()}，原因 {r['cause']}，"
            f"Gemini 在 {'左' if g_side == 0 else '右'}邊）" + ("" if bad == 0 else f"  ← 作廢（{bad} 步沒回答）"))
    log("全部打完")
    event("finish")


if __name__ == "__main__":
    main()
