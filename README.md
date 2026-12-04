# SA-UNet-SkinSeg: Simulated Annealing LR Scheduling for Skin Lesion Segmentation

> **Language**: **English** | [简体中文](docs/README.zh-Hans.md) | [繁體中文](docs/README.zh-Hant.md)

This repository contains the implementation and experimental pipeline for **BME 6145 (Applied AI for Biomedical & Healthcare Applications)**, investigating **epoch-level Simulated Annealing Learning Rate Scheduling (`SimulatedAnnealingLRScheduler`)** on U-Net skin lesion segmentation.

---

## 1. Overview & Simulated Annealing Principle

- **Core Mechanism (`code/train/sa_scheduler.py`)**:
  - Evaluates validation binary Dice (`val_dice`) as the energy objective at the end of each epoch.
  - **Exploitation (Improvement)**: When `val_dice > best_dice`, applies smooth decay (`lr * 0.96`).
  - **Exploration (Stagnation / Drop, $\Delta E \le 0$)**: Applies the **Metropolis acceptance criterion** ($P = \exp(\Delta E / T)$) to probabilistically accept a controlled upward LR perturbation in `[lr, min(initial_lr, lr * (1 + perturb_scale))]` to escape local optima; otherwise applies standard cooling (`lr * 0.95`), followed by temperature annealing `T = max(1e-4, T * cooling_rate)`.
- **Controlled Experimental Matrix (18 Runs)**:
  - **Backbone**: Standard 4-stage U-Net (`code/train/my_model.py`)
  - **Optimizer**: Locked to `AdamW` (`lr = 1e-3`, `weight_decay = 1e-5`)
  - **Loss Functions (3)**: `BCEWithLogitsLoss`, `TverskyLoss (α=0.3, β=0.7)`, and `TverskyHausdorffLoss (α=0.3, β=0.7, w_tv=0.8, w_hd=0.2)`
  - **LR Strategies (2)**: `FixedLR` (`use_sa=False`) vs. `Simulated Annealing` (`use_sa=True`)
  - **Random Seeds (3)**: `42`, `1024`, `2026` (`50` epochs each)

---

## 2. Quantitative Results

Aggregated `Mean ± Std` across 3 random seeds (`42`, `1024`, `2026`) from [assets/summary_mean_std.csv](assets/summary_mean_std.csv) ([transposed](assets/summary_mean_std_transposed.csv)):

| Metric | BCE (FixedLR) | BCE (SA) | TverskyHD (FixedLR) | TverskyHD (SA) | Tversky (FixedLR) | Tversky (SA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Runs** | 3 | 3 | 3 | 3 | 3 | 3 |
| **Val Loss** ↓ | **0.1748 ± 0.0155** | 0.1796 ± 0.0192 | 0.5522 ± 0.0421 | **0.5516 ± 0.1028** | 0.6024 ± 0.0552 | **0.5145 ± 0.0622** |
| **Dice (DSC)** ↑ | 0.8941 ± 0.0114 | **0.8958 ± 0.0162** | 0.8731 ± 0.0106 | **0.8801 ± 0.0247** | 0.8780 ± 0.0108 | **0.8870 ± 0.0073** |
| **IoU** ↑ | 0.8087 ± 0.0187 | **0.8115 ± 0.0264** | 0.7749 ± 0.0168 | **0.7865 ± 0.0391** | 0.7826 ± 0.0171 | **0.7970 ± 0.0117** |
| **Accuracy** ↑ | 0.9295 ± 0.0067 | **0.9303 ± 0.0104** | 0.9167 ± 0.0064 | **0.9197 ± 0.0151** | 0.9193 ± 0.0070 | **0.9237 ± 0.0053** |
| **Recall** ↑ | 0.8573 ± 0.0262 | **0.8632 ± 0.0209** | 0.8248 ± 0.0179 | **0.8511 ± 0.0397** | 0.8356 ± 0.0149 | **0.8609 ± 0.0040** |
| **Precision** ↑ | **0.9349 ± 0.0133** | 0.9310 ± 0.0108 | **0.9276 ± 0.0099** | 0.9118 ± 0.0112 | **0.9250 ± 0.0128** | 0.9148 ± 0.0130 |
| **PR-AUC** ↑ | **0.9676 ± 0.0047** | 0.9664 ± 0.0077 | **0.9451 ± 0.0128** | 0.9378 ± 0.0244 | 0.9384 ± 0.0101 | **0.9512 ± 0.0081** |
| **ASD** ↓ | **7.2671 ± 0.1731** | 7.3064 ± 1.2043 | **7.8475 ± 0.5927** | 7.9888 ± 1.3308 | 7.9027 ± 0.7907 | **7.8158 ± 0.2688** |
| **Boundary F1** ↑ | 0.0856 ± 0.0076 | **0.0940 ± 0.0051** | **0.0963 ± 0.0031** | 0.0935 ± 0.0087 | **0.0995 ± 0.0095** | 0.0939 ± 0.0118 |

Across all three loss functions, `SA` consistently improves **Dice (DSC)**, **IoU**, **Accuracy**, and **Recall**, with the largest gain observed under `TverskyLoss` (+0.0090 DSC, +0.0253 Recall, and lower variance across seeds).

---

## 3. Qualitative Comparison

### Primary Comparison (`TverskyLoss`, Sample `IMD284`)

![TverskyLoss Qualitative Comparison on IMD284](assets/comparison_Tversky_IMD284.jpg)

> **Observation**: Under `Fixed LR`, the predicted mask exhibits noticeable internal false-negative voids inside the lesion core. With `Simulated Annealing`, controlled LR perturbations help escape local optima, effectively filling internal holes and adhering closely to the green Ground Truth contour.

### Supplementary Comparison (`TverskyHausdorffLoss`, Sample `IMD410`)

![TverskyHausdorffLoss Qualitative Comparison on IMD410](assets/comparison_TverskyHD_IMD410.jpg)

> **Observation**: On irregular lesion boundaries, `Simulated Annealing` achieves tighter lateral boundary alignment and better preserves lower-right lesion continuity relative to the Ground Truth contour.

---

## 4. Repository Structure

- `Personal_Project/`
  - `README.md` — Project overview & results (English)
  - `Run_Pipeline_Colab.ipynb` — One-click Google Colab notebook (mounts Drive, installs dependencies, runs full pipeline)
  - `Run_Pipeline_Local.ipynb` — One-click local execution notebook
  - `assets/`
    - [summary_mean_std.csv](assets/summary_mean_std.csv) / [summary_mean_std_transposed.csv](assets/summary_mean_std_transposed.csv) — Cleaned 6-group `Mean ± Std` quantitative summary (original & transposed)
    - `comparison_Tversky_IMD284.jpg` — Primary `1×4` qualitative comparison (`TverskyLoss`)
    - `comparison_TverskyHD_IMD410.jpg` — Supplementary `1×4` qualitative comparison (`TverskyHausdorffLoss`)
  - `docs/`
    - [README.zh-Hans.md](docs/README.zh-Hans.md) / [README.zh-Hant.md](docs/README.zh-Hant.md) — Localized READMEs (简体中文 / 繁體中文)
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

## 5. Quick Start

### Option A: Local CLI / Notebook

1. Configure the task queue in `logs/tasks.yml` (each entry is popped atomically upon completion):

```yaml
- run_type: train_with_pt
  crit: tversky
  use_sa: True
  seed: 42
  use_aug: False
  epochs: 50
```

2. Run training, quantitative evaluation, and qualitative comparison sequentially from the repository root:

```bash
python -X utf8 code/train/train.py
python -X utf8 code/evaluation/metrics_evaluate.py
python -X utf8 code/evaluation/image_compare.py
```

### Option B: Google Colab (Recommended for GPU Training)

1. Upload the project folder to Google Drive (`MyDrive/Personal_Project`), including `pt_dataset/` (`train.pt`, `val.pt`) and `images_split/test/`.
2. Open `Run_Pipeline_Colab.ipynb` with **Google Colaboratory**, switch runtime to **T4 GPU**, and run all cells. See [docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md) for details.

---

## 6. Limitations & Future Work

- **Hyperparameter Calibration**: Simulated Annealing introduces additional schedule hyperparameters (initial temperature `T`, `cooling_rate`, and `perturb_scale`) that require calibration when switching across loss functions with different gradient scales.
- **Large-Lesion False Positives**: For extra-large lesions spanning most of the dermoscopic field of view, occasional false-positive predictions can still appear near peripheral skin boundaries.
- **Backbone & Adaptive Scheduling**: Current experiments are scoped to a standard 4-stage U-Net; extending SA scheduling to modern hybrid architectures or loss-aware adaptive temperature scaling remains future work.
