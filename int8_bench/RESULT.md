# 真的用 int8 計算的量化老師：板上實測（2026-12-22）

這份是換掉 demo 之前的測速紀錄。測完當天（12/22）就把板子 App 的兩個模型都換成這裡的 ONNX 版，也重打了對局（結果在根目錄的 `README.md`）。

**結論：量化老師改用 int8 計算後，推論時間從 13.3 ms 降到 6.3 ms（快 2.1 倍），檔案跟學生幾乎一樣大；但學生還是比較快（4.1 ms）。**

## 結果

三個版本都在 Arduino UNO Q 上，用同一個推論框架 ONNX Runtime 1.24.3（專門執行訓練好的模型的程式庫）測。

| 版本 | 檔案大小 | 推論時間，1 執行緒 | 推論時間，4 執行緒 | 和 float32 老師選同一方向 |
|---|---|---|---|---|
| 老師 float32 | 7,740,176 bytes | 13.28 ms（平均 13.29） | 5.20 ms（平均 5.30） | 基準 |
| **老師 int8** | **1,964,912 bytes** | **6.30 ms（平均 6.31）** | **2.42 ms（平均 2.44）** | **95.38%**（95% 信賴區間 94.95%～95.77%） |
| 蒸餾學生 float32 | 1,947,019 bytes | 4.13 ms（平均 4.14） | 1.87 ms（平均 1.90） | 86.44%（85.75%～87.10%） |

時間是中位數，取第 1 次測速；第 2 次重測的中位數相差不到 0.02 ms。

對照組：App 換版本之前用的 numpy 程式（同一時段測）

| 版本 | 1 執行緒 | 4 執行緒 | 一致率 |
|---|---|---|---|
| 量化老師（只量化權重，還原成 float32 計算） | 16.73 ms | 10.65 ms | 97.34%（97.01%～97.64%） |
| 蒸餾學生 | 5.89 ms | 5.05 ms | 同上表的學生（同一組權重） |

- 之前記錄的 11.2 ms 和 5.5 ms 是 numpy 量的，只能跟這張對照表比，不能跟上面的 ONNX Runtime 數字比。
- 換框架本身就有差：同樣是 float32 老師，4 執行緒下 numpy 10.65 ms、ONNX Runtime 5.20 ms。所以「10.65 → 2.42 ms」不能全算成 int8 的功勞，int8 的功勞是「5.20 → 2.42 ms」。

### 一致率怎麼看

- 只看老師有九成以上把握的盤面（6,830 個，占 68.3%），int8 老師 99.90% 選同一方向，學生 95.64%。int8 老師的不一致幾乎都發生在老師自己也猶豫的盤面。
- int8 計算比只量化權重多掉約 2 個百分點（97.34% → 95.38%），因為中間值也被捨入成整數。
- 一致率不是勝率。勝率要看對局，結果在 `results/int8_final_results.json`。

## 測試條件

- 板子：UNO Q，4 核心 aarch64（Kryo-V2，最高 2.0 GHz），記憶體 3.6 GB，Python 3.13.5，numpy 2.5.4（跟 App 同版）。
- 量化：ONNX Runtime 靜態量化（先用一批盤面量出每層數值的範圍，再固定換算比例）。權重每個輸出通道一個比例、對稱；輸入和中間值也是 int8；範圍用最小／最大值。
- 盤面：遊戲環境產生，一半老師對老師、一半老師對學生，依機率抽方向。校準 1,024 個（種子 101），評估 10,000 個（種子 202），彼此不重複。
- 一致率：全部在板子上算，套合法方向遮罩後取分數最高的方向。
- 測速：一次算一個盤面，只計推論本身。每種設定 4 輪 × 60 次 = 240 次，每輪先暖機 20 次，順序每輪打亂，每段用新行程。整套重做兩次。
- 測速時 snake-duel 的 App 開著但沒在對戰（約占一個核心的 3.5%），所以沒有停掉它。各輪中位數差距約 2% 以內。溫度 48～51°C。

## 怎麼確認真的用 int8

1. `board_bench.py ops` 用 ONNX Runtime 的 profiling 記錄板子上實際執行的運算子：int8 老師的 7 個卷積全是 `QLinearConv`、3 個全連接全是 `QGemm`、3 個殘差相加全是 `QLinearAdd`，輸入型別都是 int8。沒有任何 float32 的卷積或全連接。
2. 只有最前面把輸入轉成整數、最後面把結果轉回小數，共約 0.08 ms。
3. 作為對照，float32 老師執行的是 `FusedConv`、`FusedGemm`，輸入型別是 float。

完整輸出在 `results/ops.txt`。

另外核對過：ONNX 版和 PyTorch 版的 float32 輸出最大差 5.3e-05，2,000 個盤面選的方向 100% 相同。

## 限制

- 這顆 CPU 沒有 int8 點積指令（`lscpu` 沒有 `asimddp`）。有這個指令的 CPU 上，int8 的加速倍數可能不同，這裡沒測。
- 只試了一種量化設定，沒有為了提高一致率去調整。
- 評估盤面來自老師和學生的對局，對上別種對手時一致率可能不同。
- 這裡只計推論本身；App 對局時還要整理盤面，所以每步會多一點。
- `board-app/python/weights.npz` 是期中的模型（`a100_it1300.pt`），不是這裡的老師 `teacher_best.pt`，所以 numpy 對照組用的是當時的 `teacher_int8.npz`（只量化權重）。對照組的程式和 npz 換版本後已拿掉，數據留在 `results/`。

## 重現

在 repo 根目錄用 Git Bash 執行。`$ADB` 是 adb.exe 的路徑。

```bash
# 1. 筆電：建環境、匯出、量化（Python 3.11，已有 torch、onnxruntime 1.24.3）
python -m venv --system-site-packages int8_bench/.venv
int8_bench/.venv/Scripts/python -m pip install onnx==1.24.0
PYTHONIOENCODING=utf-8 int8_bench/.venv/Scripts/python int8_bench/prepare.py

# 2. 筆電：下載板子用的套件（板子的 Python 沒有 pip，所以先抓好再推過去）
python -m pip download --only-binary=:all: --python-version 3.13 --implementation cp --abi cp313 --abi abi3 --abi none \
  --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 --platform manylinux2014_aarch64 \
  -d wheels onnxruntime==1.24.3 numpy==2.5.4
python -m pip download --no-deps -d wheels pip

# 3. 推到板子上自己的資料夾，套件裝在裡面的 venv
export MSYS_NO_PATHCONV=1
"$ADB" shell 'mkdir -p /home/arduino/int8_bench'
"$ADB" push wheels /home/arduino/int8_bench/
for f in int8_bench/board_bench.py int8_bench/out/{teacher_fp32.onnx,boards.npz} \
         board-app/python/{snake_core.py,teacher_int8.onnx,student.onnx}; do "$ADB" push $f /home/arduino/int8_bench/; done
"$ADB" shell 'cd /home/arduino/int8_bench && python3 -m venv --without-pip venv && venv/bin/python $(ls wheels/pip-*.whl)/pip install --no-index --find-links wheels onnxruntime==1.24.3 numpy==2.5.4'

# 4. 板子：三項測試（不能同時跑，會互搶 CPU）
"$ADB" shell 'cd /home/arduino/int8_bench && venv/bin/python board_bench.py ops'     # 確認整數運算子
"$ADB" shell 'cd /home/arduino/int8_bench && venv/bin/python board_bench.py agree'   # 一致率，約 2 分鐘
"$ADB" shell 'cd /home/arduino/int8_bench && venv/bin/python board_bench.py time'    # 測速，約 1 分鐘
```

原始數據在 `results/`：`prepare.txt`、`ops.txt`、`agree.json`、`time_run1.json`、`time_run2.json`（每一次推論的毫秒數）。

## 回答兩個問題

1. **檔案大小還跟學生差不多嗎？** 是。int8 老師 1.96 MB，學生 1.95 MB，差不到 1%。
2. **推論時間有沒有接近學生？** 接近很多，但沒追上。1 執行緒時，老師原本是學生的 3.2 倍時間，用 int8 計算後是 1.5 倍；4 執行緒時從 2.8 倍變成 1.3 倍。原因是老師的參數是學生的 4 倍，int8 讓每次計算變便宜，但要算的次數沒有變少。
