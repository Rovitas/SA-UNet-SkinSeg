# SA-UNet-SkinSeg：基于模拟退火学习率调度的皮肤病变分割

> **Language**: [English](../README.md) | **简体中文** | [繁體中文](README.zh-Hant.md)

本仓库为 **BME 6145（Applied AI for Biomedical & Healthcare Applications）** 课程个人项目代码库，聚焦于将 **Epoch 级模拟退火学习率调度器（`SimulatedAnnealingLRScheduler`）** 应用于 U-Net 皮肤病变图像分割任务。

---

## 1. 核心特性

- **模拟退火学习率调度器（`code/train/sa_scheduler.py`）**：
  - 在每个 Epoch 验证阶段结束后，以验证集二值化 Dice 作为能量指标。
  - 当 `val_dice` 优于历史最优 `best_dice` 时，执行平稳微调衰减（`lr * 0.96`）。
  - 当 `val_dice` 未提升（$\Delta E \le 0$）时，依据 **Metropolis 准则**（$P = \exp(\Delta E / T)$）以一定概率接受 `[lr, min(initial_lr, lr * (1 + perturb_scale))]` 范围内的受控向上热扰动以跳出局部最优，否则常规降温衰减（`lr * 0.95`），并在每轮结束更新温度 `T = max(1e-4, T * cooling_rate)`。
- **严谨对照实验矩阵（18 组）**：
  - **骨干网络**：U-Net（`code/train/my_model.py`）
  - **优化器**：锁定 `AdamW`（`lr = 1e-3`，`weight_decay = 1e-5`）
  - **损失函数（3 种）**：`BCEWithLogitsLoss`、`TverskyLoss (α=0.3, β=0.7)`、`TverskyHausdorffLoss (α=0.3, β=0.7, w_tv=0.8, w_hd=0.2)`
  - **学习率策略（2 种）**：固定学习率 `FixedLR`（`use_sa=False`）vs 模拟退火动态学习率 `SA`（`use_sa=True`）
  - **随机种子（3 个）**：`42`、`1024`、`2026`（每组固定 `50` epochs）
- **自动化评估与定性对比**：
  - `code/evaluation/metrics_evaluate.py` — 自动扫描 `saved_results/` 下全部有效实验，计算 9 项指标（`Val Loss`、`DSC`、`IoU`、`Accuracy`、`Recall`、`Precision`、`PR-AUC`、`ASD`、`Boundary F1`），并分别导出单次明细表（`all_runs_metrics.csv`）与去种子分组 `Mean ± Std` 汇总表（`summary_mean_std.csv`）。
  - `code/evaluation/image_compare.py` — 生成 `1×4` 横向对比图（`Original Image | Ground Truth | Fixed LR | Simulated Annealing`，叠加绿色 Ground Truth 轮廓）。

---

## 2. 仓库结构

- `Personal_Project/`
  - [README.md](../README.md) — 项目说明（English）
  - [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb) — Google Colab 一键运行 Notebook（自动挂载 Drive、安装依赖并执行全流程）
  - [Run_Pipeline_Local.ipynb](../Run_Pipeline_Local.ipynb) — 本地环境一键运行 Notebook
  - `docs/`
    - `README.zh-Hans.md` / [README.zh-Hant.md](README.zh-Hant.md) — 中文版项目说明（简体中文 / 繁體中文）
    - [COLAB_GUIDE.md](COLAB_GUIDE.md) / [COLAB_GUIDE.zh-Hans.md](COLAB_GUIDE.zh-Hans.md) / [COLAB_GUIDE.zh-Hant.md](COLAB_GUIDE.zh-Hant.md) — Google Colab 迁移与使用指南
  - `code/`
    - `train/`
      - `sa_scheduler.py` — `SimulatedAnnealingLRScheduler` 核心实现
      - `train.py` — 训练主循环、二值化 Dice、CSV 日志（`training_log.csv`）、权重保存与 YAML 任务队列
      - `losses.py` — `TverskyLoss`、`HausdorffLoss` 与 `TverskyHausdorffLoss`
      - `my_dataset.py` — 原始图像（`MYDataset`）与 `.pt` 张量数据集（`MYDataset_From_Pt`）加载器
      - `my_model.py` — 标准 4 层编码器-解码器 U-Net 模型
    - `evaluation/`
      - `metrics_evaluate.py` — 批量定量指标评估与 `Mean ± Std` 汇总脚本
      - `image_compare.py` — `1×4` 定性分割对比拼图脚本
    - `preprocess/` — 数据集划分与 `.pt` 打包预处理脚本

---

## 3. 快速开始

### 方式 A：Google Colab（推荐 GPU 训练）

1. 将项目文件夹上传至 Google Drive（建议路径 `MyDrive/Personal_Project`），确保包含 `pt_dataset/`（`train.pt`、`val.pt`）与 `images_split/test/`。
2. 用 **Google Colaboratory** 打开 [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb)，并将运行时切换至 **T4 GPU**。
3. 点击 **Runtime -> Run all**。`logs/tasks.yml` 任务队列支持原子弹出与断线续跑。

### 方式 B：本地运行

1. 确保本地已安装 Python 3.10+ 及 `torch`、`torchvision`、`segmentation-models-pytorch`、`pyyaml`、`scipy`、`scikit-learn`、`matplotlib`、`tqdm`。
2. 在项目根目录打开 [Run_Pipeline_Local.ipynb](../Run_Pipeline_Local.ipynb) 顺序运行，或在终端执行：

```bash
python -X utf8 code/train/train.py
python -X utf8 code/evaluation/metrics_evaluate.py
python -X utf8 code/evaluation/image_compare.py
```

---

## 4. 输出产物

- `saved_results/<experiment_name>/`：`training_log.csv`、`models/best_model.pth`、`models/last_model.pth` 与损失曲线图
- `calcuMetrics/all_runs_metrics.csv`：全部有效实验的逐次测试集指标明细
- `calcuMetrics/summary_mean_std.csv`：按组别汇总的 3 次重复实验 `Mean ± Std` 表格
- `compare_img/SA_vs_FixedLR/`：`1×4` 定性分割对比图
