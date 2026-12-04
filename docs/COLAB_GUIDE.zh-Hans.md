# Google Colab 迁移与实验运行指南

> **Language**: [English](COLAB_GUIDE.md) | **简体中文** | [繁體中文](COLAB_GUIDE.zh-Hant.md)

本指南说明如何将 `Personal_Project` 上传至 Google Drive，并通过预置的 [Run_Pipeline_Colab.ipynb](../Run_Pipeline_Colab.ipynb) 在 Google Colab（GPU 环境）中一键完成 18 组对照实验、自动指标汇总与可视化对比。

---

## 1. 准备与上传目录

将本地整个 `Personal_Project` 文件夹上传至 Google Drive（建议路径为 `MyDrive/Personal_Project`）。

上传前请确认目录包含以下核心内容：

- `Run_Pipeline_Colab.ipynb`：Google Colab 一键运行 Notebook（自动挂载 Drive 并安装依赖）；本地运行请使用 `Run_Pipeline_Local.ipynb`
- `code/train/`：`train.py`、`sa_scheduler.py`、`losses.py`、`my_dataset.py`、`my_model.py`
- `code/evaluation/`：`metrics_evaluate.py`、`image_compare.py`
- `code/preprocess/`：预处理脚本
- `pt_dataset/`：`train.pt`、`val.pt`
- `images_split/test/`：测试集原图与掩码（若需在 Colab 运行 `metrics_evaluate.py` 与 `image_compare.py`）
- `logs/tasks.yml`：已预置 1 条 `debug` + 18 组 50-epoch 实验队列

> [!TIP]
> 若仅在 Colab 跑训练，必须保证 `pt_dataset/train.pt` 与 `pt_dataset/val.pt` 已上传；若需在 Colab 直接跑测试集评估与可视化拼图，请一并上传 `images_split/test/`。

---

## 2. Colab 一键启动流程

1. 在 Google Drive 中右键打开 `Personal_Project/Run_Pipeline_Colab.ipynb`，选择 **Open with → Google Colaboratory**。
2. 在 Colab 菜单栏选择 **Runtime → Change runtime type → T4 GPU**（或更高配置）。
3. 核对第一个代码 Cell 中的路径配置：
   - `DRIVE_PROJECT_PATH = "/content/drive/MyDrive/Personal_Project"`（若上传路径不同请同步修改）
4. 点击菜单栏 **Runtime → Run all**，Notebook 将自动依次执行：
   - **环境初始化**：挂载 Google Drive、切换工作目录、安装 `segmentation-models-pytorch` 并打印 GPU 状态。
   - **自动训练队列**：运行 `code/train/train.py`，按 `logs/tasks.yml` 顺序执行实验。
   - **自动指标汇总**：运行 `code/evaluation/metrics_evaluate.py`。
   - **可视化拼图**：运行 `code/evaluation/image_compare.py`。

> [!NOTE]
> - `logs/tasks.yml` 顶部保留了 1 条 `run_type: debug`（2 epochs）用于快速验证 Colab GPU 环境；若想直接开始正式实验，可先删除 `tasks.yml` 中的首条 `debug` 任务。
> - **断点续跑机制**：每弹出一个任务执行时，`train.py` 会原子更新 `logs/tasks.yml` 并将其归档至 `logs/tasks_history.yml`。若 Colab 因超时断开，重新运行 `Run_Pipeline_Colab.ipynb` 的环境初始化与训练 Cell 即可从剩余队列继续，不会重复跑已完成的组别。

---

## 3. 输出产物位置

全部运行完成后，产物均保存在 `Personal_Project/` 对应目录下：

- `saved_results/<实验名>/`：单次运行的 `training_log.csv`、`models/best_model.pth`、`models/last_model.pth` 与损失曲线图
- `calcuMetrics/all_runs_metrics.csv`：全部有效实验的逐次测试集指标明细
- `calcuMetrics/summary_mean_std.csv`：按组别（剥离 `[Seed_XX]` 后缀）汇总的 `Mean ± Std` 表格，可直接用于汇报 PPT
- `compare_img/SA_vs_FixedLR/`：`1×4` 横向对比图（`Original Image | Ground Truth | Fixed LR | Simulated Annealing`，叠加绿色 Ground Truth 轮廓）
