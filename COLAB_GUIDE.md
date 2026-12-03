# Google Colab 迁移与实验运行指南

本指南说明如何将 `Personal_Project` 上传至 Google Drive，并在 Google Colab（GPU 环境）中无缝执行 18 组对照实验、自动指标汇总与可视化对比。

---

## 1. 准备与上传目录

将本地整个 `Personal_Project` 文件夹上传至 Google Drive（建议路径为 `MyDrive/Personal_Project`）。

上传前请确认目录包含以下核心内容：

- `code/train/`：`train.py`、`sa_scheduler.py`、`losses.py`、`my_dataset.py`、`my_model.py`
- `code/evaluation/`：`metrics_evaluate.py`、`image_compare.py`
- `code/preprocess/`：预处理脚本
- `pt_dataset/`：`train.pt`、`val.pt`
- `images_split/test/`：测试集原图与掩码（若需在 Colab 运行 `metrics_evaluate.py` 与 `image_compare.py`）
- `logs/tasks.yml`：已预置 1 条 `debug` + 18 组 50-epoch 实验队列

> [!TIP]
> 若仅在 Colab 跑训练，必须保证 `pt_dataset/train.pt` 与 `pt_dataset/val.pt` 已上传；若需在 Colab 直接跑测试集评估与可视化拼图，请一并上传 `images_split/test/`。

---

## 2. Colab Notebook 启动步骤

在 Google Colab 中新建 Notebook，依次执行以下 Cell：

### Step 1：切换至 GPU 运行时并挂载 Google Drive

在 Colab 菜单栏选择 **Runtime → Change runtime type → T4 GPU**（或更高配置），然后运行：

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 2：进入项目目录并安装依赖

Colab 默认已安装 PyTorch、NumPy、SciPy、Scikit-learn、Matplotlib 与 PyYAML，仅需补充安装 `segmentation-models-pytorch`：

```bash
%cd /content/drive/MyDrive/Personal_Project
!pip install -q segmentation-models-pytorch
```

验证 GPU 与目录是否就绪：

```python
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
```

### Step 3：启动自动实验队列

直接运行 `train.py`，脚本会自动读取 `logs/tasks.yml` 并按顺序执行实验：

```bash
!python -X utf8 code/train/train.py
```

> [!NOTE]
> - `logs/tasks.yml` 顶部保留了 1 条 `run_type: debug`（2 epochs）用于快速验证 Colab GPU 环境；若想直接开始正式实验，可先删除 `tasks.yml` 中的首条 `debug` 任务。
> - **断点续跑机制**：每弹出一个任务执行时，`train.py` 会原子更新 `logs/tasks.yml` 并将其归档至 `logs/tasks_history.yml`。若 Colab 因超时断开，重新挂载 Drive 后再次运行 `!python -X utf8 code/train/train.py` 即可从剩余队列继续，不会重复跑已完成的组别。

---

## 3. 实验后自动评估与对比图生成

全部 18 组训练完成后，所有权重与日志会保存在 `saved_results/<实验名>/` 下（含 `training_log.csv`、`models/best_model.pth`、`models/last_model.pth`）。

### 3.1 批量计算测试集指标与 Mean ± Std 汇总

```bash
!python -X utf8 code/evaluation/metrics_evaluate.py
```

运行后将在 `calcuMetrics/` 自动生成：
- `calcuMetrics/all_runs_metrics.csv`：全部有效实验的逐次指标明细
- `calcuMetrics/summary_mean_std.csv`：按组别（剥离 `[Seed_XX]` 后缀）汇总的 `Mean ± Std` 表格，可直接用于汇报 PPT

### 3.2 生成 FixedLR vs SA 可视化对比图

```bash
!python -X utf8 code/evaluation/image_compare.py
```

运行后将在 `compare_img/SA_vs_FixedLR/` 下生成 `1×4` 横向对比图（`Original Image | Ground Truth | Fixed LR | Simulated Annealing`，叠加绿色 Ground Truth 轮廓）。
