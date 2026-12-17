"""產生微調用的 Colab 筆記本：python build_finetune_notebook.py → snake_finetune_colab.ipynb
微調 = 從練好的老師（models/a100_it1300.pt）接著練，同歸於盡改成扣分，讓它學會一樣長時別對撞。"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


src = (HERE / "snake_duel.py").read_text(encoding="utf-8")
tests = (HERE / "test_rules.py").read_text(encoding="utf-8")

cells = [
    md("""
# 雙人貪食蛇：微調老師（修掉「同歸於盡」）

1. 上方選單 **執行階段 → 變更執行階段類型** 選 **A100 GPU**，按儲存。
2. 從上到下依序執行每一格，第 3 格會自動從 GitHub 下載老師模型。
3. 微調約 35 分鐘。中途斷線沒關係：每 5 分鐘存到 Google Drive 的 `snake-duel/ft1/`，重新執行就會接著練。
4. **做完記得「執行階段 → 中斷連線並刪除執行階段」**，不然會一直扣運算單元。
"""),
    md("## 1. 確認 GPU"),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    md("## 2. 掛載 Google Drive（存檔放這裡，斷線不會不見）"),
    code("""
from google.colab import drive
drive.mount('/content/drive')
SAVE_DIR = '/content/drive/MyDrive/snake-duel/ft1'              # 微調的存檔（不會動到原本的 run1）
TEACHER = '/content/drive/MyDrive/snake-duel/a100_it1300.pt'    # 老師模型放這裡
"""),
    md("## 3. 下載老師模型（期中重做 repo 裡的 `models/a100_it1300.pt`，只有第一次會下載）"),
    code("""
import os, urllib.request
URL = 'https://github.com/411221310-Ray/unoq-snake-duel/raw/main/models/a100_it1300.pt'
if not os.path.exists(TEACHER):
    os.makedirs(os.path.dirname(TEACHER), exist_ok=True)
    urllib.request.urlretrieve(URL, TEACHER)
print('老師模型：', TEACHER, os.path.getsize(TEACHER), 'bytes（應該是 7744311）')
"""),
    md("## 4. 寫入程式檔、載入"),
    code("%%writefile snake_duel.py\n" + src),
    code("%%writefile test_rules.py\n" + tests),
    code("""
import importlib, snake_duel
importlib.reload(snake_duel)
from snake_duel import *
"""),
    md("## 5. 規則測試（應該全部 PASS）"),
    code("!python test_rules.py"),
    md("""
## 6. 微調（約 35 分鐘）

跟原本訓練不一樣的四個設定：
- `init_from=TEACHER`：從老師的權重開始，不從零開始。
- `mutual_death_penalty=0.5`：同歸於盡兩邊各扣 0.5 分（原本是 0，跟平手一樣）。
- `lr=1e-4`：學習率從 3e-4 降到 1e-4，小步調整，避免忘掉原本會的。
- `food_reward=0.0`：不再給吃食物的小獎勵，只看輸贏（老師練到後面也已經是 0）。

每 50 輪評估一次，第一欄會印「對老師（微調起點）勝率」；**對規則 AI 的「平」應該要往下掉**。

練完會直接做第 7 格的比較、把結果存成 Drive 的 `compare.json`，
最後**自動中斷連線並刪除執行階段**（`runtime.unassign()`），人不在電腦前也不會一直扣點數。
"""),
    code("""
MINUTES = 35   # A100 用 35；L4 改成 60
import json, torch
from google.colab import runtime
try:
    cfg = Config(save_dir=SAVE_DIR, init_from=TEACHER, mutual_death_penalty=0.5, lr=1e-4, food_reward=0.0)
    trainer = Trainer(cfg)
    trainer.train(minutes=MINUTES)
    # 練完直接比較新舊老師（每組 4,096 局成對對局、每步選機率最高的方向），結果也存到 Drive 的 compare.json
    dev = torch.device('cuda')
    old = load_model(TEACHER, dev)
    new = load_model(os.path.join(SAVE_DIR, 'latest_model.pt'), dev)
    res = {}
    for name, a, b in (('舊老師 vs 規則 AI', old, RuleBot()),
                       ('新老師 vs 規則 AI', new, RuleBot()),
                       ('新老師 vs 舊老師', new, old)):
        r = evaluate(a, b, old.cfg, dev, 4096, greedy=True)
        res[name] = r
        print(f"{name}：勝 {r['win']:.1%} 平 {r['draw']:.1%} 負 {r['loss']:.1%}")
    with open(os.path.join(SAVE_DIR, 'compare.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
finally:
    runtime.unassign()   # 不管成功或出錯，最後都中斷連線並刪除執行階段，不再扣點數
"""),
    md("""
## 7. 新老師 vs 舊老師：誰比較強？

每組 4,096 局成對對局，每步都選機率最高的方向（跟板子上一樣）。誤差約 ±1.5%。
- 新老師對規則 AI 的「平」比舊老師少、「勝」沒掉 → 微調成功。
- 新老師對舊老師勝率超過 50% → 新的比較強。
"""),
    code("""
import torch
dev = torch.device('cuda')
old = load_model(TEACHER, dev)
new = load_model(os.path.join(SAVE_DIR, 'latest_model.pt'), dev)
for name, a, b in (('舊老師 vs 規則 AI', old, RuleBot()),
                   ('新老師 vs 規則 AI', new, RuleBot()),
                   ('新老師 vs 舊老師 ', new, old)):
    r = evaluate(a, b, old.cfg, dev, 4096, greedy=True)
    print(f"{name}：勝 {r['win']:.1%} 平 {r['draw']:.1%} 負 {r['loss']:.1%}")
"""),
    md("## 8. 下載新老師\n存到電腦的 `snake-duel\\models\\`，改名成 `a100_ft1.pt`（舊的 `a100_it1300.pt` 不要蓋掉）。"),
    code("""
from google.colab import files
files.download(os.path.join(SAVE_DIR, 'latest_model.pt'))
"""),
]

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": cells,
}
out = HERE / "snake_finetune_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
