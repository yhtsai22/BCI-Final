# BCI 腦控車：Hybrid 版

閉眼（alpha 腦波）= 前進，頭往左／右轉（陀螺儀）= 左／右轉。

## 安裝

需要 Python 3.11–3.13。

```bash
uv venv .venv --python 3.13 && uv pip install -r requirements.txt
```

## 1. 校正

### alpha 校正（每個駕駛、每台頭戴裝置做一次）

```bash
python alpha/record.py
```

- 響 1 聲閉眼，響 2 聲睜眼。預設 8 輪，約 2 分鐘。
- 趕時間可以縮短成約 48 秒：`python alpha/record.py --trials 4 --open-s 6 --closed-s 6`
- 錄完會自動分析。判定「適合」或「勉強可用」才會存成 `alpha_calibration.json`；判定「不適合」就撥開 O1/O2 下的頭髮再錄一次。

### 轉頭校正（每個駕駛、每台頭戴裝置做一次）

```bash
python head/record.py
```

- 照提示依序「不動 → 頭往左轉 → 頭往右轉」，每步倒數 3 秒、錄 2 秒，約 20 秒。
- 用開車時會用的速度轉頭。失敗會自動重來，最多 3 次。
- 成功會存成 `head_calibration.json`。

## 2. 執行

```bash
python starter_car.py
```

啟動時要看到這兩行，代表兩個校正都有生效：

- `[OK] Alpha control on`：沒有的話車子不能前進，先跑 `alpha/record.py`。
- `[OK] Head-turn control on`：沒有的話車子不能轉彎，先跑 `head/record.py`。

| 參數 | 說明 |
| :--- | :--- |
| `--port COM13` | 指定車子的 COM port（預設自動偵測） |
| `--stream 083703` | 指定頭戴裝置（預設 083703） |
