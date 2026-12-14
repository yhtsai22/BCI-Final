# BCI 腦控車：純 EEG 版（SSVEP ＋ alpha）

**純 EEG 版**：前進、左轉、右轉、停止全部只用腦波

## 控制方式

畫面上有三個以不同頻率閃爍的方塊，中間有一個 `+` 讓眼睛休息。

| 指令 | 怎麼做 | 訊號 |
| :--- | :--- | :--- |
| 前進 | 看一下上方方塊 → 持續前進（latch），眼睛可回到 `+` 休息 | SSVEP |
| 左轉／右轉 | 看左／右方塊 → 看著就一直轉，移開後回到前進 | SSVEP |
| 停止 | 閉眼 → 停車並解除 latch | alpha |

- SSVEP 是畫面驅動的反應，不太受緊張影響，適合混亂的比賽現場。
- 前進用 latch，不用一直盯著閃爍，比較不累。
- 頻率避開 8–13 Hz（alpha 範圍），避免誤判。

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

# 2. 挑頻率：從排名前面挑 3 個（避開 8–13 Hz、不能有兩倍關係，最強的給前進）
python ssvep/record.py --freqs "6.5,7.5,14,16,17,19"

# 3. alpha 校正（閉眼停車用，約 2 分鐘；響 1 聲閉眼、2 聲睜眼）
python alpha/record.py

# 4. SSVEP 校正（約 3 分鐘；黃框 = 要看的方塊；現場重校可加 --quick）
python ssvep/calibrate_drive.py --freqs 14 16 18 --fullscreen

# 5. 先不接車看 log，再接真車（綠框 = 目前執行的指令）
python starter_car_eeg.py --mock-car
python starter_car_eeg.py --fullscreen
```

步驟 3、4 錄完會自動分析，判定「適合／勉強可用／不適合」，可用才會寫出校正檔（`alpha_calibration.json`、`ssvep_drive_calibration.json`），主程式啟動時自動讀取。重新分析：`python alpha/analyze.py`、`python ssvep/drive_analysis.py`（加 `--force` 可硬存）。

### 常用參數

| 參數 | 說明 |
| :--- | :--- |
| `--stream 083703` | 鎖定我們的頭戴裝置（預設），找不到就停止 |
| `--port COM13` | 指定車子 COM port（預設自動偵測） |
| `--slow-steps 3` | 啟動時降速幾段（0 = 不調） |
| `--no-display` | 不自動開閃爍畫面 |
| `--mock-car` / `--replay <資料夾>` | 模擬車子／用錄好的資料測試 |

### Log

```
[14:03:12] z[F +4.7 L -0.5 R -1.3] thr 2.0     | Alpha -0.24  | FORWARD (latched)  | Command: '1' (FORWARD)
```

`z[F L R]` = 三個方塊的反應強度（以看 `+` 時為基準），最高的超過 `thr` 才算數；`ART` = 雜訊太大不判斷；`Alpha` 後面有 `*` = 判定閉眼。

## 程式流程

```
ssvep/record.py ──> 挑 3 個頻率
alpha/record.py ──> alpha/analyze.py ──> alpha_calibration.json ─────────┐
ssvep/calibrate_drive.py ──> ssvep/drive_analysis.py ──> ssvep_drive_calibration.json
                                                                         ▼
starter_car_eeg.py：每 0.2 秒取 O1/O2/Pz 最新資料
  1. alpha 判定閉眼？ ──是──> 停車、解除 latch
  2. SSVEP：3–45 Hz 帶通 → 三個頻率各算 CCA 相關 → 以看 + 時的平均／標準差換成 z
     → 最高 z ≥ 門檻且領先第二名 → 候選
  3. 狀態機：同一候選連續 3 次（0.6 秒）才確認
     前進 → latch；左／右 → 轉到該方塊 0.4 秒沒被偵測為止，之後回到前進
```

**校正判定**：以交叉驗證模擬開車（每次留一輪測試），三個方塊成功率都 ≥ 80% 且誤觸 ≤ 1 次／分鐘為「適合」，≥ 60% 且 ≤ 3 次為「勉強可用」。分析視窗會在 1／1.5／2 秒中挑表現夠好的最短者。

**安全機制**：2 秒沒收到 EEG 自動停車；`Ctrl+C` 一定送停車；校正檔不是這台頭戴裝置做的、或判定不適合，就拒絕啟動。

## 調參數

| 檔案 | 參數（預設） | 說明 |
| :--- | :--- | :--- |
| `bci_car/ssvep_drive.py` | `CONFIRM_N`（3） | 確認所需連續次數，調大較少誤觸但較慢 |
| `bci_car/ssvep_drive.py` | `RELEASE_S`（0.4） | 轉彎常中斷就調大 |
| `bci_car/alpha.py` | `ON_HOLD_S` / `OFF_HOLD_S`（0.6 / 0.4） | 閉眼／睜眼要維持多久 |
| `calibrate_drive.py` | `--contrast`（0.7） | 閃爍對比，越低越不累但反應越弱 |

改完用 `--replay` 跑同一份錄音比較。

## 常見問題

| 狀況 | 處理 |
| :--- | :--- |
| SSVEP 判定不適合 | 重新挑頻率、提高 `--contrast`、檢查 O1/O2；仍不行改用 Hybrid 版 |
| 兩個方塊常混淆 | 看混淆矩陣，換一個頻率差較遠的 |
| 轉彎中斷／停不下來 | 調大 `RELEASE_S`／提早移開視線 |
| 閉眼停不下來 | 重做 `alpha/record.py` |
| log 一直 `ART` | 電極接觸不良或身體在動 |
| `Headset '083703' not found` | Cygnus 沒串流，或用 `--stream` 指定 |

## 檔案結構

```
starter_car_eeg.py        主程式（custom_bci_controller）
ssvep/drive_display.py    三方塊閃爍畫面
ssvep/calibrate_drive.py  SSVEP 校正；drive_analysis.py 分析與判定
alpha/record.py           alpha 校正；analyze.py 分析與判定
bci_car/                  偵測器、狀態機、主迴圈（校正和開車共用）
core/                     課程提供的車子與 LSL 模組
```
