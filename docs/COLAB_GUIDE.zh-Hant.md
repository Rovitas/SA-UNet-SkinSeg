# Google Colab 遷移與實驗運行指南

> **Language**: [English](COLAB_GUIDE.md) | [简体中文](COLAB_GUIDE.zh-Hans.md) | **繁體中文**

本指南說明如何將 `Personal_Project` 上傳至 Google Drive，並透過預置的 [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb) 在 Google Colab（GPU 環境）中一鍵完成 18 組對照實驗、自動指標彙總與視覺化對比。

---

## 1. 準備與上傳目錄

將本地整個 `Personal_Project` 資料夾上傳至 Google Drive（建議路徑為 `MyDrive/Personal_Project`）。

上傳前請確認目錄包含以下核心內容：

- `Run_Pipeline_Colab.ipynb`：Google Colab 一鍵運行 Notebook（自動掛載 Drive 並安裝依賴）；本地運行請使用 `Run_Pipeline_Local.ipynb`
- `code/train/`：`train.py`、`sa_scheduler.py`、`losses.py`、`my_dataset.py`、`my_model.py`
- `code/evaluation/`：`metrics_evaluate.py`、`image_compare.py`
- `code/preprocess/`：預處理腳本
- `pt_dataset/`：`train.pt`、`val.pt`
- `images_split/test/`：測試集原圖與遮罩（若需在 Colab 運行 `metrics_evaluate.py` 與 `image_compare.py`）
- `logs/tasks.yml`：已預置 1 條 `debug` + 18 組 50-epoch 實驗佇列

> [!TIP]
> 若僅在 Colab 跑訓練，必須保證 `pt_dataset/train.pt` 與 `pt_dataset/val.pt` 已上傳；若需在 Colab 直接跑測試集評估與視覺化拼圖，請一併上傳 `images_split/test/`。

---

## 2. Colab 一鍵啟動流程

1. 在 Google Drive 中右鍵打開 `Personal_Project/Run_Pipeline_Colab.ipynb`，選擇 **Open with → Google Colaboratory**。
2. 在 Colab 選單列選擇 **Runtime → Change runtime type → T4 GPU**（或更高配置）。
3. 核對第一個程式碼 Cell 中的路徑配置：
   - `DRIVE_PROJECT_PATH = "/content/drive/MyDrive/Personal_Project"`（若上傳路徑不同請同步修改）
4. 點擊選單列 **Runtime → Run all**，Notebook 將自動依序執行：
   - **環境初始化**：掛載 Google Drive、切換工作目錄、安裝 `segmentation-models-pytorch` 並印出 GPU 狀態。
   - **自動訓練佇列**：運行 `code/train/train.py`，按 `logs/tasks.yml` 順序執行實驗。
   - **自動指標彙總**：運行 `code/evaluation/metrics_evaluate.py`。
   - **視覺化拼圖**：運行 `code/evaluation/image_compare.py`。

> [!NOTE]
> - `logs/tasks.yml` 頂部保留了 1 條 `run_type: debug`（2 epochs）用於快速驗證 Colab GPU 環境；若想直接開始正式實驗，可先刪除 `tasks.yml` 中的首條 `debug` 任務。
> - **斷點續跑機制**：每彈出一個任務執行時，`train.py` 會原子更新 `logs/tasks.yml` 並將其歸檔至 `logs/tasks_history.yml`。若 Colab 因逾時斷開，重新運行 `Run_Pipeline_Colab.ipynb` 的環境初始化與訓練 Cell 即可從剩餘佇列繼續，不會重複跑已完成的組別。

---

## 3. 輸出產物位置

全部運行完成後，產物均儲存在 `Personal_Project/` 對應目錄下：

- `saved_results/<實驗名>/`：單次運行的 `training_log.csv`、`models/best_model.pth`、`models/last_model.pth` 與損失曲線圖
- `calcuMetrics/all_runs_metrics.csv`：全部有效實驗的逐次測試集指標明細
- `calcuMetrics/summary_mean_std.csv`：按組別（剝離 `[Seed_XX]` 後綴）彙總的 `Mean ± Std` 表格，可直接用於匯報 PPT
- `compare_img/SA_vs_FixedLR/`：`1×4` 橫向對比圖（`Original Image | Ground Truth | Fixed LR | Simulated Annealing`，疊加綠色 Ground Truth 輪廓）
