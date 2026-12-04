# SA-UNet-SkinSeg：基於模擬退火學習率調度的皮膚病變分割

> **Language**: [English](../README.md) | [简体中文](README.zh-Hans.md) | **繁體中文**

本倉庫為 **BME 6145（Applied AI for Biomedical & Healthcare Applications）** 課程個人專案程式碼庫，聚焦於將 **Epoch 級模擬退火學習率調度器（`SimulatedAnnealingLRScheduler`）** 應用於 U-Net 皮膚病變影像分割任務。

---

## 1. 專案簡介與模擬退火調度原理

- **核心調度機制（`code/train/sa_scheduler.py`）**：
  - 在每個 Epoch 驗證階段結束後，以驗證集二值化 Dice（`val_dice`）作為能量指標。
  - **局部開發（效能提升）**：當 `val_dice > best_dice` 時，執行平穩微調衰減（`lr * 0.96`）。
  - **熱擾動探索（停滯或回落，$\Delta E \le 0$）**：依據 **Metropolis 接受準則**（$P = \exp(\Delta E / T)$）以一定機率接受 `[lr, min(initial_lr, lr * (1 + perturb_scale))]` 範圍內的受控向上學習率擾動以跳出局部最優；否則執行常規降溫衰減（`lr * 0.95`），並在每輪結束更新溫度 `T = max(1e-4, T * cooling_rate)`。
- **嚴謹對照實驗矩陣（18 組）**：
  - **骨幹網路**：標準 4 層 U-Net（`code/train/my_model.py`）
  - **優化器**：鎖定 `AdamW`（`lr = 1e-3`，`weight_decay = 1e-5`）
  - **損失函數（3 種）**：`BCEWithLogitsLoss`、`TverskyLoss (α=0.3, β=0.7)`、`TverskyHausdorffLoss (α=0.3, β=0.7, w_tv=0.8, w_hd=0.2)`
  - **學習率策略（2 種）**：固定學習率 `FixedLR`（`use_sa=False`）vs 模擬退火動態學習率 `SA`（`use_sa=True`）
  - **隨機種子（3 個）**：`42`、`1024`、`2026`（每組固定 `50` epochs）

---

## 2. 定量實驗結果（Quantitative Results）

基於 3 個隨機種子（`42`、`1024`、`2026`）彙總的 `Mean ± Std` 指標（源自 [assets/summary_mean_std.csv](../assets/summary_mean_std.csv) | [轉置版](../assets/summary_mean_std_transposed.csv)）：

| 指標 | BCE (FixedLR) | BCE (SA) | TverskyHD (FixedLR) | TverskyHD (SA) | Tversky (FixedLR) | Tversky (SA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **次數** | 3 | 3 | 3 | 3 | 3 | 3 |
| **Val Loss** ↓ | **0.1748 ± 0.0155** | 0.1796 ± 0.0192 | 0.5522 ± 0.0421 | **0.5516 ± 0.1028** | 0.6024 ± 0.0552 | **0.5145 ± 0.0622** |
| **Dice (DSC)** ↑ | 0.8941 ± 0.0114 | **0.8958 ± 0.0162** | 0.8731 ± 0.0106 | **0.8801 ± 0.0247** | 0.8780 ± 0.0108 | **0.8870 ± 0.0073** |
| **IoU** ↑ | 0.8087 ± 0.0187 | **0.8115 ± 0.0264** | 0.7749 ± 0.0168 | **0.7865 ± 0.0391** | 0.7826 ± 0.0171 | **0.7970 ± 0.0117** |
| **Accuracy** ↑ | 0.9295 ± 0.0067 | **0.9303 ± 0.0104** | 0.9167 ± 0.0064 | **0.9197 ± 0.0151** | 0.9193 ± 0.0070 | **0.9237 ± 0.0053** |
| **Recall** ↑ | 0.8573 ± 0.0262 | **0.8632 ± 0.0209** | 0.8248 ± 0.0179 | **0.8511 ± 0.0397** | 0.8356 ± 0.0149 | **0.8609 ± 0.0040** |
| **Precision** ↑ | **0.9349 ± 0.0133** | 0.9310 ± 0.0108 | **0.9276 ± 0.0099** | 0.9118 ± 0.0112 | **0.9250 ± 0.0128** | 0.9148 ± 0.0130 |
| **PR-AUC** ↑ | **0.9676 ± 0.0047** | 0.9664 ± 0.0077 | **0.9451 ± 0.0128** | 0.9378 ± 0.0244 | 0.9384 ± 0.0101 | **0.9512 ± 0.0081** |
| **ASD** ↓ | **7.2671 ± 0.1731** | 7.3064 ± 1.2043 | **7.8475 ± 0.5927** | 7.9888 ± 1.3308 | 7.9027 ± 0.7907 | **7.8158 ± 0.2688** |
| **Boundary F1** ↑ | 0.0856 ± 0.0076 | **0.0940 ± 0.0051** | **0.0963 ± 0.0031** | 0.0935 ± 0.0087 | **0.0995 ± 0.0095** | 0.0939 ± 0.0118 |

在全部 3 種損失函數下，`SA` 策略均穩定提升了 **Dice (DSC)**、**IoU**、**Accuracy** 與 **Recall**，其中在 `TverskyLoss` 下提升最為顯著（DSC +0.0090，Recall +0.0253，且跨種子變異數更低）。

---

## 3. 定性對比（Qualitative Comparison）

### 主打效果圖（`TverskyLoss`，樣本 `IMD284`）

![TverskyLoss 定性對比 IMD284](../assets/comparison_Tversky_IMD284.jpg)

> **觀察結論**：`Fixed LR` 在病灶內部出現了明顯的假陰性空洞；引入模擬退火學習率調度後，模型跳出局部最優，顯著改善了病灶內部空洞填充效果，並與綠色 Ground Truth 輪廓更加貼合。

### 補充效果圖（`TverskyHausdorffLoss`，樣本 `IMD410`）

![TverskyHausdorffLoss 定性對比 IMD410](../assets/comparison_TverskyHD_IMD410.jpg)

> **觀察結論**：面對不規則邊緣病灶，模擬退火策略在病灶兩側及右下方區域展現出更緊緻的邊緣貼合度與區域連續性。

---

## 4. 倉庫結構

- `Personal_Project/`
  - [README.md](../README.md) — 專案說明（English）
  - [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb) — Google Colab 一鍵運行 Notebook（自動掛載 Drive、安裝依賴並執行全流程）
  - [Run_Pipeline_Local.ipynb](../Run_Pipeline_Local.ipynb) — 本地環境一鍵運行 Notebook
  - `assets/`
    - [summary_mean_std.csv](../assets/summary_mean_std.csv) / [summary_mean_std_transposed.csv](../assets/summary_mean_std_transposed.csv) — 清理後的 6 組定量指標彙總表（原表與轉置版）
    - `comparison_Tversky_IMD284.jpg` — 主打定性對比圖（`TverskyLoss`）
    - `comparison_TverskyHD_IMD410.jpg` — 補充定性對比圖（`TverskyHausdorffLoss`）
  - `docs/`
    - [README.zh-Hans.md](README.zh-Hans.md) / `README.zh-Hant.md` — 中文版專案說明（简体中文 / 繁體中文）
    - [COLAB_GUIDE.md](COLAB_GUIDE.md) / [COLAB_GUIDE.zh-Hans.md](COLAB_GUIDE.zh-Hans.md) / [COLAB_GUIDE.zh-Hant.md](COLAB_GUIDE.zh-Hant.md) — Google Colab 遷移與使用指南
  - `code/`
    - `train/`
      - `sa_scheduler.py` — `SimulatedAnnealingLRScheduler` 核心實作
      - `train.py` — 訓練主迴圈、二值化 Dice、CSV 日誌（`training_log.csv`）、權重儲存與 YAML 任務佇列
      - `losses.py` — `TverskyLoss`、`HausdorffLoss` 與 `TverskyHausdorffLoss`
      - `my_dataset.py` — 原始影像（`MYDataset`）與 `.pt` 張量資料集（`MYDataset_From_Pt`）載入器
      - `my_model.py` — 標準 4 層編碼器-解碼器 U-Net 模型
    - `evaluation/`
      - `metrics_evaluate.py` — 批量定量指標評估與 `Mean ± Std` 彙總腳本
      - `image_compare.py` — `1×4` 定性分割對比拼圖腳本
    - `preprocess/` — 資料集劃分與 `.pt` 打包預處理腳本

---

## 5. 快速開始

### 方式 A：本地 CLI / Notebook 運行

1. 在 `logs/tasks.yml` 中配置實驗任務佇列（每完成一項將原子彈出）：

```yaml
- run_type: train_with_pt
  crit: tversky
  use_sa: True
  seed: 42
  use_aug: False
  epochs: 50
```

2. 在專案根目錄依序執行訓練、定量評估與定性對比腳本：

```bash
python -X utf8 code/train/train.py
python -X utf8 code/evaluation/metrics_evaluate.py
python -X utf8 code/evaluation/image_compare.py
```

### 方式 B：Google Colab（推薦 GPU 訓練）

1. 將專案資料夾上傳至 Google Drive（`MyDrive/Personal_Project`），確保包含 `pt_dataset/`（`train.pt`、`val.pt`）與 `images_split/test/`。
2. 用 **Google Colaboratory** 打開 [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb)，將執行階段切換至 **T4 GPU** 並運行全部儲存格。詳見 [COLAB_GUIDE.zh-Hant.md](COLAB_GUIDE.zh-Hant.md)。

---

## 6. 局限性與未來工作（Limitations & Future Work）

- **超參數標定敏感性**：模擬退火引入了額外的超參數（初始溫度 `T`、衰減率 `cooling_rate` 與擾動幅度 `perturb_scale`），在切換不同量級的損失函數時需重新標定。
- **超大佔比病灶邊緣假陽性**：當病灶幾乎覆蓋整個皮膚鏡視野時，外圍皮膚邊界處仍偶發少量假陽性預測。
- **骨幹網路與自適應調度擴展**：當前實驗聚焦於標準 4 層 U-Net，後續可將模擬退火調度進一步拓展至混合架構或結合損失尺度自適應的溫度衰減策略。
