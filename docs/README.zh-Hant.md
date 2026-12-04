# SA-UNet-SkinSeg：基於模擬退火學習率調度的皮膚病變分割

> **Language**: [English](../README.md) | [简体中文](README.zh-Hans.md) | **繁體中文**

本倉庫為 **BME 6145（Applied AI for Biomedical & Healthcare Applications）** 課程個人專案程式碼庫，聚焦於將 **Epoch 級模擬退火學習率調度器（`SimulatedAnnealingLRScheduler`）** 應用於 U-Net 皮膚病變影像分割任務。

---

## 1. 核心特性

- **模擬退火學習率調度器（`code/train/sa_scheduler.py`）**：
  - 在每個 Epoch 驗證階段結束後，以驗證集二值化 Dice 作為能量指標。
  - 當 `val_dice` 優於歷史最優 `best_dice` 時，執行平穩微調衰減（`lr * 0.96`）。
  - 當 `val_dice` 未提升（$\Delta E \le 0$）時，依據 **Metropolis 準則**（$P = \exp(\Delta E / T)$）以一定機率接受 `[lr, min(initial_lr, lr * (1 + perturb_scale))]` 範圍內的受控向上熱擾動以跳出局部最優，否則常規降溫衰減（`lr * 0.95`），並在每輪結束更新溫度 `T = max(1e-4, T * cooling_rate)`。
- **嚴謹對照實驗矩陣（18 組）**：
  - **骨幹網路**：U-Net（`code/train/my_model.py`）
  - **優化器**：鎖定 `AdamW`（`lr = 1e-3`，`weight_decay = 1e-5`）
  - **損失函數（3 種）**：`BCEWithLogitsLoss`、`TverskyLoss (α=0.3, β=0.7)`、`TverskyHausdorffLoss (α=0.3, β=0.7, w_tv=0.8, w_hd=0.2)`
  - **學習率策略（2 種）**：固定學習率 `FixedLR`（`use_sa=False`）vs 模擬退火動態學習率 `SA`（`use_sa=True`）
  - **隨機種子（3 個）**：`42`、`1024`、`2026`（每組固定 `50` epochs）
- **自動化評估與定性對比**：
  - `code/evaluation/metrics_evaluate.py` — 自動掃描 `saved_results/` 下全部有效實驗，計算 9 項指標（`Val Loss`、`DSC`、`IoU`、`Accuracy`、`Recall`、`Precision`、`PR-AUC`、`ASD`、`Boundary F1`），並分別匯出單次明細表（`all_runs_metrics.csv`）與去種子分組 `Mean ± Std` 彙總表（`summary_mean_std.csv`）。
  - `code/evaluation/image_compare.py` — 生成 `1×4` 橫向對比圖（`Original Image | Ground Truth | Fixed LR | Simulated Annealing`，疊加綠色 Ground Truth 輪廓）。

---

## 2. 倉庫結構

- `Personal_Project/`
  - [README.md](../README.md) — 專案說明（English）
  - [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb) — Google Colab 一鍵運行 Notebook（自動掛載 Drive、安裝依賴並執行全流程）
  - [Run_Pipeline_Local.ipynb](../Run_Pipeline_Local.ipynb) — 本地環境一鍵運行 Notebook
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

## 3. 快速開始

### 方式 A：Google Colab（推薦 GPU 訓練）

1. 將專案資料夾上傳至 Google Drive（建議路徑 `MyDrive/Personal_Project`），確保包含 `pt_dataset/`（`train.pt`、`val.pt`）與 `images_split/test/`。
2. 用 **Google Colaboratory** 打開 [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb)，並將執行階段切換至 **T4 GPU**。
3. 點擊 **Runtime -> Run all**。`logs/tasks.yml` 任務佇列支援原子彈出與斷線續跑。

### 方式 B：本地運行

1. 確保本地已安裝 Python 3.10+ 及 `torch`、`torchvision`、`segmentation-models-pytorch`、`pyyaml`、`scipy`、`scikit-learn`、`matplotlib`、`tqdm`。
2. 在專案根目錄打開 [Run_Pipeline_Local.ipynb](../Run_Pipeline_Local.ipynb) 依序運行，或在終端執行：

```bash
python -X utf8 code/train/train.py
python -X utf8 code/evaluation/metrics_evaluate.py
python -X utf8 code/evaluation/image_compare.py
```

---

## 4. 輸出產物

- `saved_results/<experiment_name>/`：`training_log.csv`、`models/best_model.pth`、`models/last_model.pth` 與損失曲線圖
- `calcuMetrics/all_runs_metrics.csv`：全部有效實驗的逐次測試集指標明細
- `calcuMetrics/summary_mean_std.csv`：按組別彙總的 3 次重複實驗 `Mean ± Std` 表格
- `compare_img/SA_vs_FixedLR/`：`1×4` 定性分割對比圖
