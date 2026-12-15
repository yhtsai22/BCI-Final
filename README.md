# BCI 腦控車：Hybrid 版（閉眼 alpha ＋ 轉頭）

**Hybrid 版**：前進用 alpha 腦波，左右轉用頭戴裝置的陀螺儀；每個指令都只動一小段

## 控制方式

駕駛由隊友口頭指揮：要前進就閉眼，車子走完一段後睜眼，準備下一次。

| 指令 | 怎麼做 | 訊號 |
| :--- | :--- | :--- |
| 前進 | 閉眼 → O1/O2 的 alpha（8–13 Hz）維持高檔 0.8 秒 → 前進一段（1 秒）；要再前進，先睜眼再閉眼 | EEG（alpha） |
| 左轉／右轉 | 頭往左／右轉 → 轉一小段（約 0.27 秒） | 陀螺儀 |
| 停止 | 每段動作做完自動停 | — |

- 閉眼時 alpha 會升高好幾倍，幾乎每個人都有，訊號明顯。
- 轉頭由陀螺儀判斷，不受腦波雜訊影響。

## 環境安裝

需要 Python **3.11–3.13**。

```bash
uv venv .venv --python 3.13 && uv pip install -r requirements.txt
# 或：python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## 使用流程

```bash
# 1. 檢查訊號
python manual_test.py --test-eeg

# 2. alpha 校正（約 2 分鐘；響 1 聲閉眼、2 聲睜眼）
python alpha/record.py

# 3. 先不接車看 log（第一次會做轉頭校正：不動 → 左轉 → 右轉）
python starter_car.py --mock-car

# 4. 接上真車
python starter_car.py

# 左右轉角度不一樣時：量出各自轉 45 度要幾秒（連轉 4 次，目標剛好轉 180 度）
python car_turn_test.py left
python car_turn_test.py right
```

步驟 2 錄完會自動分析，判定「適合／勉強可用／不適合」，可用才會寫出 `alpha_calibration.json`，主程式啟動時自動讀取。重新分析：`python alpha/analyze.py`（加 `--force` 可硬存）。轉頭校正存成 `head_calibration.json`，要重做加 `--calibrate-head`。

### 常用參數

| 參數 | 說明 |
| :--- | :--- |
| `--stream 083703` | 鎖定我們的頭戴裝置（預設），找不到就停止 |
| `--port COM13` | 指定車子 COM port（預設自動偵測） |
| `--slow-steps 3` | 啟動時降速幾段（0 = 不調） |
| `--calibrate-head` | 重做轉頭校正 |
| `--mock-car` / `--replay <資料夾>` | 模擬車子／用錄好的資料測試 |

### Log

```
[14:03:12] Alpha -0.05/-0.19 CLOSED     | Head   +12% | GO   | Command: '1' (FORWARD)
```

`Alpha 值/門檻` = 目前 alpha 特徵與閉眼門檻；`CLOSED`／`open` = 眼睛狀態；`ART` = 雜訊太大不判斷；`Head` = 轉頭速度佔觸發門檻的 %（超過 100% 轉彎，正 = 左），`RET` = 判定為頭轉回來、不觸發；`GO`／`TURN`／`IDLE` = 前進／轉彎／停止；`WAIT` = 這次閉眼的前進已用掉，睜眼後才能再觸發。

## 程式流程

```
alpha/record.py ──> alpha/analyze.py ──> alpha_calibration.json ─┐
starter_car.py 第一次執行 ──> 轉頭校正 ──> head_calibration.json ─┤
                                                                  ▼
starter_car.py：每 0.2 秒取最新資料
  1. 陀螺儀偵測到轉頭？       ──是──> 左／右轉約 0.27 秒，之後 3 秒不理會頭部動作
     （頭轉回來不會觸發反向：轉彎後、或頭有轉但太慢沒觸發後，反方向會被擋住，
       直到看到頭轉回來為止；頭停在旁邊很久也一樣，最長擋到冷卻結束後 4 秒）
  2. alpha 剛從睜眼變成閉眼？ ──是──> 前進 1 秒（轉彎期間及之後 0.5 秒不更新 alpha）
  3. 動作時間到就停止（迴圈會在動作結束的時間點準時送停車）
```

**alpha 校正**：每段丟掉前 1.5 秒，切成 1 秒視窗；找個人 alpha 頻率（7–13 Hz 中閉眼比睜眼高最多者，取 ± 2 Hz）；特徵為 `log10(alpha 功率 / 4–30 Hz 功率)`。比較 O1／O2／Pz 組合，以交叉驗證（每次留一輪測試）算出 AUC、偵測率、誤觸率。AUC ≥ 0.90、偵測 ≥ 80%、誤觸 ≤ 5% 為「適合」；AUC ≥ 0.75、偵測 ≥ 50%、誤觸 ≤ 10% 為「勉強可用」。

**開車時的 alpha 判定**：特徵連續 0.8 秒高於門檻才算閉眼，連續 0.4 秒低於較低門檻才算睜眼（遲滯，避免來回跳）。

**安全機制**：2 秒沒收到 EEG 自動停車；停車後 1 秒內重複送停車指令（防藍牙掉指令）；`Ctrl+C` 一定送停車；校正檔不是這台頭戴裝置做的，就拒絕使用。

## 調參數

| 檔案 | 參數（預設） | 說明 |
| :--- | :--- | :--- |
| `starter_car.py` | `TURN_LEFT_S` / `TURN_RIGHT_S`（0.8 / 3） | 每次左／右轉幾秒，用 `car_turn_test.py` 量出轉 45 度的時間 |
| `starter_car.py` | `FORWARD_S`（1.0） | 每次閉眼前進幾秒 |
| `starter_car.py` | `TURN_COOLDOWN_S`（3.0） | 轉完多久內不理會頭部動作 |
| `bci_car/alpha.py` | `ON_HOLD_S` / `OFF_HOLD_S`（0.8 / 0.4） | 閉眼／睜眼要維持多久，調小反應快但易誤觸 |
| `bci_car/head.py` | `HEAD_TURN_RATIO`（0.5） | 轉頭靈敏度，越小越靈敏 |
| `bci_car/head.py` | `HEAD_MOVE_RATIO`（0.35） | 多大的動作算「頭有動」（觸發門檻的比例），用來辨認轉回來 |
| `bci_car/head.py` | `RETURN_BLOCK_S`（4.0） | 頭有動但沒觸發後，多久內反方向視為轉回來 |

改完用 `--replay` 跑同一份錄音比較。

## 常見問題

| 狀況 | 處理 |
| :--- | :--- |
| alpha 判定不適合 | 撥開 O1/O2 下的頭髮、確認電極貼緊再錄；閉眼要放鬆、不要咬牙 |
| 閉眼後很久才前進 | 調小 `ON_HOLD_S`，或看 `report.png` 門檻是否太高 |
| 睜眼時誤前進 | 重新校正，或調大 `ON_HOLD_S` |
| log 一直 `ART` | 電極接觸不良或身體在動 |
| `Head-turn control is off` | Cygnus 沒送陀螺儀資料 |
| `Headset '083703' not found` | Cygnus 沒串流，或用 `--stream` 指定 |

## 檔案結構

```
starter_car.py        主程式（custom_bci_controller）
alpha/record.py       alpha 校正；analyze.py 分析與判定
bci_car/              alpha 偵測器、轉頭偵測、主迴圈（校正和開車共用）
core/                 課程提供的車子與 LSL 模組
```
