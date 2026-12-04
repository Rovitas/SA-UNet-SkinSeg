# Google Colab Migration & Execution Guide

> **Language**: **English** | [简体中文](COLAB_GUIDE.zh-Hans.md) | [繁體中文](COLAB_GUIDE.zh-Hant.md)

This guide explains how to upload `Personal_Project` to Google Drive and run all 18 controlled experiments, automated metric aggregation, and qualitative comparison panels in one click using [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb) on Google Colab (GPU runtime).

---

## 1. Folder Preparation & Upload

Upload the entire `Personal_Project` folder to Google Drive (recommended path: `MyDrive/Personal_Project`).

Before uploading, verify that the folder includes:

- `Run_Pipeline_Colab.ipynb`: One-click Google Colab notebook (mounts Drive and installs dependencies automatically; use `Run_Pipeline_Local.ipynb` for local runs)
- `code/train/`: `train.py`, `sa_scheduler.py`, `losses.py`, `my_dataset.py`, `my_model.py`
- `code/evaluation/`: `metrics_evaluate.py`, `image_compare.py`
- `code/preprocess/`: Preprocessing utilities
- `pt_dataset/`: `train.pt`, `val.pt`
- `images_split/test/`: Test images and masks (required if running `metrics_evaluate.py` and `image_compare.py` on Colab)
- `logs/tasks.yml`: Pre-populated queue with 1 `debug` sanity-check entry + 18 full 50-epoch runs

> [!TIP]
> For training only, `pt_dataset/train.pt` and `pt_dataset/val.pt` are required. To run test-set evaluation and visual comparison directly on Colab, also upload `images_split/test/`.

---

## 2. One-Click Colab Launch

1. In Google Drive, right-click `Personal_Project/Run_Pipeline_Colab.ipynb` and select **Open with -> Google Colaboratory**.
2. In the Colab menu, go to **Runtime -> Change runtime type -> T4 GPU** (or a higher GPU tier).
3. Verify the Drive path in the first code cell:
   - `DRIVE_PROJECT_PATH = "/content/drive/MyDrive/Personal_Project"` (update if uploaded to a different Drive path)
4. Click **Runtime -> Run all**. The notebook will sequentially execute:
   - **Environment Setup**: Mount Google Drive, switch working directory, install `segmentation-models-pytorch`, and print GPU status.
   - **Experiment Queue**: Run `code/train/train.py` across `logs/tasks.yml`.
   - **Metric Aggregation**: Run `code/evaluation/metrics_evaluate.py`.
   - **Qualitative Comparison**: Run `code/evaluation/image_compare.py`.

> [!NOTE]
> - `logs/tasks.yml` includes a `run_type: debug` (2 epochs) entry at the top for quick GPU verification; remove it if you want to start full 50-epoch training immediately.
> - **Resume Support**: Whenever a task starts, `train.py` atomically pops it from `logs/tasks.yml` and archives it to `logs/tasks_history.yml`. If Colab disconnects due to timeout, re-run the setup and training cells in `Run_Pipeline_Colab.ipynb` to resume from the remaining queue without repeating completed runs.

---

## 3. Output Artifacts

Once finished, all outputs are saved under `Personal_Project/`:

- `saved_results/<experiment_name>/`: Per-run `training_log.csv`, `models/best_model.pth`, `models/last_model.pth`, and loss curve plot
- `calcuMetrics/all_runs_metrics.csv`: Per-run test metrics across all evaluated models
- `calcuMetrics/summary_mean_std.csv`: Grouped `Mean ± Std` summary across seeds (ready for reporting)
- `compare_img/SA_vs_FixedLR/`: `1×4` horizontal comparison panels (`Original Image | Ground Truth | Fixed LR | Simulated Annealing` with green Ground Truth contours)
