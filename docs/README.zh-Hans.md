# SA-UNet-SkinSeg：基于模拟退火学习率调度的皮肤病变分割

> **Language**: [English](../README.md) | **简体中文** | [繁體中文](README.zh-Hant.md)

本仓库为 **BME 6145（Applied AI for Biomedical & Healthcare Applications）** 课程个人项目代码库，聚焦于将 **Epoch 级模拟退火学习率调度器（`SimulatedAnnealingLRScheduler`）** 应用于 U-Net 皮肤病变图像分割任务。

---

## 1. 项目简介与模拟退火调度原理

- **核心调度机制（`code/train/sa_scheduler.py`）**：
  - 在每个 Epoch 验证阶段结束后，以验证集二值化 Dice（`val_dice`）作为能量指标。
  - **局部开发（性能提升）**：当 `val_dice > best_dice` 时，执行平稳微调衰减（`lr * 0.96`）。
  - **热扰动探索（停滞或回落，$\Delta E \le 0$）**：依据 **Metropolis 接受准则**（$P = \exp(\Delta E / T)$）以一定概率接受 `[lr, min(initial_lr, lr * (1 + perturb_scale))]` 范围内的受控向上学习率扰动以跳出局部最优；否则执行常规降温衰减（`lr * 0.95`），并在每轮结束更新温度 `T = max(1e-4, T * cooling_rate)`。
- **严谨对照实验矩阵（18 组）**：
  - **骨干网络**：标准 4 层 U-Net（`code/train/my_model.py`）
  - **优化器**：锁定 `AdamW`（`lr = 1e-3`，`weight_decay = 1e-5`）
  - **损失函数（3 种）**：`BCEWithLogitsLoss`、`TverskyLoss (α=0.3, β=0.7)`、`TverskyHausdorffLoss (α=0.3, β=0.7, w_tv=0.8, w_hd=0.2)`
  - **学习率策略（2 种）**：固定学习率 `FixedLR`（`use_sa=False`）vs 模拟退火动态学习率 `SA`（`use_sa=True`）
  - **随机种子（3 个）**：`42`、`1024`、`2026`（每组固定 `50` epochs）

---

## 2. 定量实验结果（Quantitative Results）

基于 3 个随机种子（`42`、`1024`、`2026`）汇总的 `Mean ± Std` 指标（源自 [assets/summary_mean_std.csv](../assets/summary_mean_std.csv) | [转置版](../assets/summary_mean_std_transposed.csv)）：

| 指标 | BCE (FixedLR) | BCE (SA) | TverskyHD (FixedLR) | TverskyHD (SA) | Tversky (FixedLR) | Tversky (SA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **次数** | 3 | 3 | 3 | 3 | 3 | 3 |
| **Val Loss** ↓ | **0.1748 ± 0.0155** | 0.1796 ± 0.0192 | 0.5522 ± 0.0421 | **0.5516 ± 0.1028** | 0.6024 ± 0.0552 | **0.5145 ± 0.0622** |
| **Dice (DSC)** ↑ | 0.8941 ± 0.0114 | **0.8958 ± 0.0162** | 0.8731 ± 0.0106 | **0.8801 ± 0.0247** | 0.8780 ± 0.0108 | **0.8870 ± 0.0073** |
| **IoU** ↑ | 0.8087 ± 0.0187 | **0.8115 ± 0.0264** | 0.7749 ± 0.0168 | **0.7865 ± 0.0391** | 0.7826 ± 0.0171 | **0.7970 ± 0.0117** |
| **Accuracy** ↑ | 0.9295 ± 0.0067 | **0.9303 ± 0.0104** | 0.9167 ± 0.0064 | **0.9197 ± 0.0151** | 0.9193 ± 0.0070 | **0.9237 ± 0.0053** |
| **Recall** ↑ | 0.8573 ± 0.0262 | **0.8632 ± 0.0209** | 0.8248 ± 0.0179 | **0.8511 ± 0.0397** | 0.8356 ± 0.0149 | **0.8609 ± 0.0040** |
| **Precision** ↑ | **0.9349 ± 0.0133** | 0.9310 ± 0.0108 | **0.9276 ± 0.0099** | 0.9118 ± 0.0112 | **0.9250 ± 0.0128** | 0.9148 ± 0.0130 |
| **PR-AUC** ↑ | **0.9676 ± 0.0047** | 0.9664 ± 0.0077 | **0.9451 ± 0.0128** | 0.9378 ± 0.0244 | 0.9384 ± 0.0101 | **0.9512 ± 0.0081** |
| **ASD** ↓ | **7.2671 ± 0.1731** | 7.3064 ± 1.2043 | **7.8475 ± 0.5927** | 7.9888 ± 1.3308 | 7.9027 ± 0.7907 | **7.8158 ± 0.2688** |
| **Boundary F1** ↑ | 0.0856 ± 0.0076 | **0.0940 ± 0.0051** | **0.0963 ± 0.0031** | 0.0935 ± 0.0087 | **0.0995 ± 0.0095** | 0.0939 ± 0.0118 |

在全部 3 种损失函数下，`SA` 策略均稳定提升了 **Dice (DSC)**、**IoU**、**Accuracy** 与 **Recall**，其中在 `TverskyLoss` 下提升最为显著（DSC +0.0090，Recall +0.0253，且跨种子方差更低）。

---

## 3. 定性对比（Qualitative Comparison）

### 主打效果图（`TverskyLoss`，样本 `IMD284`）

![TverskyLoss 定性对比 IMD284](../assets/comparison_Tversky_IMD284.jpg)

> **观察结论**：`Fixed LR` 在病灶内部出现了明显的假阴性空洞；引入模拟退火学习率调度后，模型跳出局部最优，显著改善了病灶内部空洞填充效果，并与绿色 Ground Truth 轮廓更加贴合。

### 补充效果图（`TverskyHausdorffLoss`，样本 `IMD410`）

![TverskyHausdorffLoss 定性对比 IMD410](../assets/comparison_TverskyHD_IMD410.jpg)

> **观察结论**：面对不规则边缘病灶，模拟退火策略在病灶两侧及右下方区域展现出更紧致的边缘贴合度与区域连续性。

---

## 4. 仓库结构

- `Personal_Project/`
  - [README.md](../README.md) — 项目说明（English）
  - [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb) — Google Colab 一键运行 Notebook（自动挂载 Drive、安装依赖并执行全流程）
  - [Run_Pipeline_Local.ipynb](../Run_Pipeline_Local.ipynb) — 本地环境一键运行 Notebook
  - `assets/`
    - [summary_mean_std.csv](../assets/summary_mean_std.csv) / [summary_mean_std_transposed.csv](../assets/summary_mean_std_transposed.csv) — 清理后的 6 组定量指标汇总表（原表与转置版）
    - `comparison_Tversky_IMD284.jpg` — 主打定性对比图（`TverskyLoss`）
    - `comparison_TverskyHD_IMD410.jpg` — 补充定性对比图（`TverskyHausdorffLoss`）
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

## 5. 快速开始

### 方式 A：本地 CLI / Notebook 运行

1. 在 `logs/tasks.yml` 中配置实验任务队列（每完成一项将原子弹出）：

```yaml
- run_type: train_with_pt
  crit: tversky
  use_sa: True
  seed: 42
  use_aug: False
  epochs: 50
```

2. 在项目根目录依次执行训练、定量评估与定性对比脚本：

```bash
python -X utf8 code/train/train.py
python -X utf8 code/evaluation/metrics_evaluate.py
python -X utf8 code/evaluation/image_compare.py
```

### 方式 B：Google Colab（推荐 GPU 训练）

1. 将项目文件夹上传至 Google Drive（`MyDrive/Personal_Project`），确保包含 `pt_dataset/`（`train.pt`、`val.pt`）与 `images_split/test/`。
2. 用 **Google Colaboratory** 打开 [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb)，将运行时切换至 **T4 GPU** 并运行全部单元格。详见 [COLAB_GUIDE.zh-Hans.md](COLAB_GUIDE.zh-Hans.md)。

---

## 6. 局限性与未来工作（Limitations & Future Work）

- **超参数标定敏感性**：模拟退火引入了额外的超参数（初始温度 `T`、衰减率 `cooling_rate` 与扰动幅度 `perturb_scale`），在切换不同量级的损失函数时需重新标定。
- **超大占比病灶边缘假阳性**：当病灶几乎覆盖整个皮肤镜视野时，外围皮肤边界处仍偶发少量假阳性预测。
- **骨干网络与自适应调度扩展**：当前实验聚焦于标准 4 层 U-Net，后续可将模拟退火调度进一步拓展至混合架构或结合损失尺度自适应的温度衰减策略。
