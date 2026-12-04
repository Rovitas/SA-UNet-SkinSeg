# SA-UNet-SkinSeg: Simulated Annealing LR Scheduling for Skin Lesion Segmentation

> **Language**: **English** | [简体中文](docs/README.zh-Hans.md) | [繁體中文](docs/README.zh-Hant.md)

This repository contains the implementation and experimental pipeline for **BME 6145 (Applied AI for Biomedical & Healthcare Applications)**, investigating **epoch-level Simulated Annealing Learning Rate Scheduling (`SimulatedAnnealingLRScheduler`)** on U-Net skin lesion segmentation.

---

## 1. Key Highlights

- **Simulated Annealing LR Scheduler (`code/train/sa_scheduler.py`)**:
  - Uses validation binary Dice as the energy objective at the end of each epoch.
  - When `val_dice` improves over `best_dice`, applies smooth decay (`lr * 0.96`).
  - When `val_dice` stagnates or drops ($\Delta E \le 0$), applies the **Metropolis criterion** ($P = \exp(\Delta E / T)$) to probabilistically accept a controlled upward LR perturbation in `[lr, min(initial_lr, lr * (1 + perturb_scale))]` to escape local optima, otherwise cools down (`lr * 0.95`), followed by temperature annealing `T = max(1e-4, T * cooling_rate)`.
- **Controlled Experimental Matrix (18 Runs)**:
  - **Backbone**: U-Net (`code/train/my_model.py`)
  - **Optimizer**: Locked to `AdamW` (`lr = 1e-3`, `weight_decay = 1e-5`)
  - **Loss Functions (3)**: `BCEWithLogitsLoss`, `TverskyLoss (α=0.3, β=0.7)`, and `TverskyHausdorffLoss (α=0.3, β=0.7, w_tv=0.8, w_hd=0.2)`
  - **LR Strategies (2)**: `FixedLR` (`use_sa=False`) vs. `Simulated Annealing` (`use_sa=True`)
  - **Random Seeds (3)**: `42`, `1024`, `2026` (`50` epochs each)
- **Automated Evaluation & Visualization**:
  - `code/evaluation/metrics_evaluate.py` — automatically scans `saved_results/`, computes 9 quantitative metrics (`Val Loss`, `DSC`, `IoU`, `Accuracy`, `Recall`, `Precision`, `PR-AUC`, `ASD`, `Boundary F1`), and exports both per-run details (`all_runs_metrics.csv`) and grouped `Mean ± Std` summaries (`summary_mean_std.csv`).
  - `code/evaluation/image_compare.py` — generates `1×4` qualitative comparison panels (`Original Image | Ground Truth | Fixed LR | Simulated Annealing`) with green Ground Truth contours.

---

## 2. Repository Structure

- `Personal_Project/`
  - `README.md` — Project overview (English)
  - `Run_Pipeline_Colab.ipynb` — One-click Google Colab notebook (mounts Drive, installs dependencies, runs full pipeline)
  - `Run_Pipeline_Local.ipynb` — One-click local execution notebook
  - `docs/`
    - `README.zh-Hans.md` / `README.zh-Hant.md` — Localized READMEs (简体中文 / 繁體中文)
    - [COLAB_GUIDE.md](docs/COLAB_GUIDE.md) / [COLAB_GUIDE.zh-Hans.md](docs/COLAB_GUIDE.zh-Hans.md) / [COLAB_GUIDE.zh-Hant.md](docs/COLAB_GUIDE.zh-Hant.md) — Google Colab migration guides
  - `code/`
    - `train/`
      - `sa_scheduler.py` — `SimulatedAnnealingLRScheduler` implementation
      - `train.py` — Training loop, binary Dice, CSV logging (`training_log.csv`), checkpointing, and YAML task queue
      - `losses.py` — `TverskyLoss`, `HausdorffLoss`, and `TverskyHausdorffLoss`
      - `my_dataset.py` — Dataset loaders for raw images (`MYDataset`) and `.pt` tensors (`MYDataset_From_Pt`)
      - `my_model.py` — Standard 4-stage U-Net architecture
    - `evaluation/`
      - `metrics_evaluate.py` — Batch metric evaluator and `Mean ± Std` aggregator
      - `image_compare.py` — `1×4` qualitative comparison panel generator
    - `preprocess/` — Dataset splitting and `.pt` conversion utilities

---

## 3. Quick Start

### Option A: Google Colab (Recommended for GPU Training)

1. Upload the project folder to Google Drive (`MyDrive/Personal_Project`), including `pt_dataset/` (`train.pt`, `val.pt`) and `images_split/test/`.
2. Open `Run_Pipeline_Colab.ipynb` with **Google Colaboratory** and switch runtime to **T4 GPU**.
3. Run all cells (`Runtime -> Run all`). The YAML queue in `logs/tasks.yml` supports atomic task popping and resuming after disconnection.

### Option B: Local Execution

1. Ensure Python 3.10+ with `torch`, `torchvision`, `segmentation-models-pytorch`, `pyyaml`, `scipy`, `scikit-learn`, `matplotlib`, and `tqdm` is installed.
2. Open `Run_Pipeline_Local.ipynb` from the repository root and run cells sequentially, or run via CLI:

```bash
python -X utf8 code/train/train.py
python -X utf8 code/evaluation/metrics_evaluate.py
python -X utf8 code/evaluation/image_compare.py
```

---

## 4. Outputs

- `saved_results/<experiment_name>/`: `training_log.csv`, `models/best_model.pth`, `models/last_model.pth`, and loss curve plot
- `calcuMetrics/all_runs_metrics.csv`: Per-run quantitative metrics across all discovered models
- `calcuMetrics/summary_mean_std.csv`: Grouped `Mean ± Std` summary across the 3 random seeds
- `compare_img/SA_vs_FixedLR/`: `1×4` qualitative segmentation comparison panels
