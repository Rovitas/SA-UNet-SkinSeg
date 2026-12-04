# -*- coding: utf-8 -*-
import csv
import logging
import os
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from losses import TverskyHausdorffLoss
from my_dataset import MYDataset, MYDataset_From_Pt
from my_model import UNet
from sa_scheduler import SimulatedAnnealingLRScheduler

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed=42):
    """Set global random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_unique_dir(base_dir):
    """Create a unique directory to prevent overwriting existing results."""
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        return base_dir

    suffix = "_new"
    counter = 0
    while True:
        new_dir = f"{base_dir}{suffix}{counter if counter > 0 else ''}"
        if not os.path.exists(new_dir):
            os.makedirs(new_dir)
            return new_dir
        counter += 1


def setup_logger(log_file):
    """Configure dual-stream logging to both file and console."""
    logger = logging.getLogger("Trainer")
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def compute_binary_dice(logits, targets, eps=1e-6):
    """Binarize logits with sigmoid > 0.5 and compute batch-averaged Dice score."""
    preds = (torch.sigmoid(logits) > 0.5).float()
    targets_bin = (targets > 0.5).float()

    batch_size = preds.shape[0]
    preds_flat = preds.view(batch_size, -1)
    targets_flat = targets_bin.view(batch_size, -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice_per_sample = (2.0 * intersection + eps) / (union + eps)
    return dice_per_sample.mean().item()


def get_dataloaders(run_type, use_aug, project_root):
    """Build training and validation dataloaders according to run_type."""
    run_type = run_type.lower()

    if run_type == "debug":
        pt_filename = "train_aug.pt" if use_aug else "train.pt"
        pt_train = os.path.join(project_root, "pt_dataset", pt_filename)
        pt_val = os.path.join(project_root, "pt_dataset", "val.pt")
        transform = transforms.Compose([transforms.Resize((256, 256))])

        logging.info("[Debug Mode] Loading PT dataset and slicing top 5 samples.")
        full_train_dataset = MYDataset_From_Pt(pt_file=pt_train, transform=transform)
        full_val_dataset = MYDataset_From_Pt(pt_file=pt_val, transform=transform)

        train_dataset = torch.utils.data.Subset(full_train_dataset, range(min(5, len(full_train_dataset))))
        val_dataset = torch.utils.data.Subset(full_val_dataset, range(min(5, len(full_val_dataset))))

    elif run_type == "train_with_img":
        train_dir = os.path.join(project_root, "images_split", "train")
        val_dir = os.path.join(project_root, "images_split", "val")
        transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
        train_dataset = MYDataset(base_dir=train_dir, transform=transform)
        val_dataset = MYDataset(base_dir=val_dir, transform=transform)

    elif run_type == "train_with_pt":
        pt_filename = "train_aug.pt" if use_aug else "train.pt"
        pt_train = os.path.join(project_root, "pt_dataset", pt_filename)
        pt_val = os.path.join(project_root, "pt_dataset", "val.pt")
        transform = transforms.Compose([transforms.Resize((256, 256))])

        logging.info(f"Loading PT dataset: {pt_filename}")
        train_dataset = MYDataset_From_Pt(pt_file=pt_train, transform=transform)
        val_dataset = MYDataset_From_Pt(pt_file=pt_val, transform=transform)
    else:
        raise ValueError(f"Unknown run_type: {run_type}")

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)
    return train_loader, val_loader


def get_optimizer(model, set_decay=1e-5, lr=0.001):
    """Build the locked AdamW optimizer (default lr=0.001)."""
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=set_decay)
    wd_str = f"{set_decay}" if set_decay == 0 else f"{set_decay:.0e}"
    opt_tag = f"AdamW_wd_{wd_str}"
    return optimizer, opt_tag


def get_criterion(crit_name, loss_params):
    """Build the loss function (restricted to bce, tversky, and tversky_hd)."""
    crit_name = crit_name.lower()

    if crit_name in ("bce", "default"):
        criterion = nn.BCEWithLogitsLoss()
        crit_tag = "BCELoss"
    elif crit_name == "tversky":
        p = loss_params['tversky']
        criterion = smp.losses.TverskyLoss(mode="binary", alpha=p['alpha'], beta=p['beta'])
        crit_tag = f"TverskyLoss(a{p['alpha']}_b{p['beta']})"
    elif crit_name == "tversky_hd":
        p = loss_params['tversky_hd']
        criterion = TverskyHausdorffLoss(
            tversky_alpha=p['alpha'],
            tversky_beta=p['beta'],
            hd_alpha=1.0,
            hd_sample_points=100,
            weight_tversky=p['w_tv'],
            weight_hd=p['w_hd'],
        )
        crit_tag = f"TverskyHD(a{p['alpha']}_b{p['beta']}w{p['w_tv']}_{p['w_hd']})"
    else:
        criterion = nn.BCEWithLogitsLoss()
        crit_tag = "BCELoss"
        logging.warning(f"⚠️ Unknown criterion: {crit_name}, using BCE as default.")

    return criterion, crit_tag


def train_model(
    model, criterion, optimizer, train_loader, val_loader,
    num_epochs, device, task_dir, resume_path=None, seed=None,
    task_name=None, use_sa=False
):
    models_dir = os.path.join(task_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)

    log_file = os.path.join(task_dir, f"{task_name}.log")
    csv_log_path = os.path.join(task_dir, "training_log.csv")
    plot_path = os.path.join(task_dir, f'seed_{seed}_loss_curve.png')

    logger = setup_logger(log_file)

    total_samples = len(train_loader.dataset)
    total_vals = len(val_loader.dataset)
    if total_samples == 0 or total_vals == 0:
        raise ValueError("No training or validation samples found! Check your dataset path.")

    scheduler = (
        SimulatedAnnealingLRScheduler(optimizer, initial_lr=optimizer.param_groups[0]['lr'])
        if use_sa else None
    )

    logger.info("=" * 60)
    logger.info("🚀 TRAINING STARTED")
    logger.info(f"Task Name: {task_name}")
    logger.info(f"Resume path: {os.path.abspath(resume_path) if resume_path else 'None'}")
    logger.info(f"Total training samples: {total_samples}")
    logger.info(f"Total validation samples: {total_vals}")
    logger.info(f"Device: {device}")
    logger.info(f"Model: {model.__class__.__name__}")
    logger.info(f"Loss function: {criterion}")
    logger.info(f"LR Strategy: {'Simulated Annealing' if use_sa else 'Fixed LR'}")
    logger.info(f"Initial Learning rate: {optimizer.param_groups[0]['lr']}")
    logger.info(f"Batch size: {train_loader.batch_size}")
    logger.info(f"Total epochs: {num_epochs}")
    logger.info(f"Seed sets: {seed}")
    logger.info("=" * 60)

    start_epoch = 0
    best_val_dice = -1.0
    best_epoch = -1

    if resume_path and os.path.exists(resume_path):
        logger.info(f"🔄 Loading checkpoint from: {os.path.abspath(resume_path)}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_dice = checkpoint.get('best_val_dice', best_val_dice)
        best_epoch = checkpoint.get('best_epoch', -1)
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logger.info(f"▶ Resuming training from epoch {start_epoch}")
    else:
        logger.info("🆕 Starting training from scratch")

    model = model.to(device)
    train_losses = []
    val_losses = []
    start_time = time.time()

    csv_fieldnames = ['epoch', 'lr', 'train_loss', 'train_dice', 'val_loss', 'val_dice']
    write_csv_header = not os.path.exists(csv_log_path) or os.path.getsize(csv_log_path) == 0

    try:
        with open(csv_log_path, 'a', newline='', encoding='utf-8') as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fieldnames)
            if write_csv_header:
                csv_writer.writeheader()
                csv_file.flush()

            for epoch in range(start_epoch, num_epochs):
                epoch_start = time.time()
                epoch_lr = optimizer.param_groups[0]['lr']
                logger.info(f'Epoch {epoch + 1}/{num_epochs} started (lr={epoch_lr:.6g})')

                model.train()
                running_loss = 0.0
                running_dice = 0.0

                train_pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}] Train", leave=False)
                for images, labels in train_pbar:
                    images, labels = images.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    batch_n = images.size(0)
                    running_loss += loss.item() * batch_n
                    running_dice += compute_binary_dice(outputs.detach(), labels) * batch_n
                    train_pbar.set_postfix({'loss': f"{loss.item():.4f}"})

                epoch_train_loss = running_loss / total_samples
                epoch_train_dice = running_dice / total_samples

                model.eval()
                val_running_loss = 0.0
                val_running_dice = 0.0
                with torch.no_grad():
                    val_pbar = tqdm(val_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}] Val  ", leave=False)
                    for images, labels in val_pbar:
                        images, labels = images.to(device), labels.to(device)
                        outputs = model(images)
                        loss = criterion(outputs, labels)

                        batch_n = images.size(0)
                        val_running_loss += loss.item() * batch_n
                        val_running_dice += compute_binary_dice(outputs, labels) * batch_n
                        val_pbar.set_postfix({'loss': f"{loss.item():.4f}"})

                epoch_val_loss = val_running_loss / total_vals
                epoch_val_dice = val_running_dice / total_vals

                train_losses.append(epoch_train_loss)
                val_losses.append(epoch_val_loss)

                csv_writer.writerow({
                    'epoch': epoch + 1,
                    'lr': f"{epoch_lr:.8g}",
                    'train_loss': f"{epoch_train_loss:.6f}",
                    'train_dice': f"{epoch_train_dice:.6f}",
                    'val_loss': f"{epoch_val_loss:.6f}",
                    'val_dice': f"{epoch_val_dice:.6f}",
                })
                csv_file.flush()

                epoch_duration = time.time() - epoch_start
                logger.info(
                    f" → Train Loss: {epoch_train_loss:.6f} | Train Dice: {epoch_train_dice:.6f} | "
                    f"Val Loss: {epoch_val_loss:.6f} | Val Dice: {epoch_val_dice:.6f} | "
                    f"Epoch time: {epoch_duration:.2f}s"
                )

                if scheduler is not None:
                    next_lr = scheduler.step(epoch_val_dice)
                    logger.info(f" 🔥 SA Scheduler updated lr: {epoch_lr:.6g} → {next_lr:.6g} (T={scheduler.temp:.4f})")

                if epoch_val_dice > best_val_dice:
                    best_val_dice = epoch_val_dice
                    best_epoch = epoch + 1
                    best_model_path = os.path.join(models_dir, 'best_model.pth')
                    ckpt = {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': epoch_val_loss,
                        'val_dice': epoch_val_dice,
                        'best_val_dice': best_val_dice,
                        'best_epoch': best_epoch,
                    }
                    if scheduler is not None:
                        ckpt['scheduler_state_dict'] = scheduler.state_dict()
                    torch.save(ckpt, best_model_path)
                    logger.info(f"🏆 New best model saved (val_dice={best_val_dice:.6f}) → best_model.pth")

                if epoch == num_epochs - 1:
                    last_model_path = os.path.join(models_dir, 'last_model.pth')
                    ckpt = {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': epoch_train_loss,
                        'val_loss': epoch_val_loss,
                        'val_dice': epoch_val_dice,
                        'best_val_dice': best_val_dice,
                        'best_epoch': best_epoch,
                    }
                    if scheduler is not None:
                        ckpt['scheduler_state_dict'] = scheduler.state_dict()
                    torch.save(ckpt, last_model_path)
                    logger.info("💾 Saved final model → last_model.pth")

    except KeyboardInterrupt:
        logger.warning("⚠️ Training interrupted by user (Ctrl+C)")
    except Exception as e:
        logger.error(f"❌ Training failed with error: {str(e)}")
        raise

    finally:
        actual_epochs = len(train_losses)
        if actual_epochs > 0 and len(train_losses) == len(val_losses):
            plt.figure(figsize=(10, 6))
            x_axis = range(start_epoch + 1, start_epoch + actual_epochs + 1)
            plt.plot(x_axis, train_losses, label='Train Loss', linewidth=2)
            plt.plot(x_axis, val_losses, label='Validation Loss', linewidth=2)
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss Curve')
            plt.grid(True)
            plt.legend()
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

        total_time = time.time() - start_time
        hours, rem = divmod(total_time, 3600)
        minutes, seconds = divmod(rem, 60)

        logger.info("\n" + "=" * 60)
        logger.info("✅ TRAINING FINISHED")
        logger.info(f"Total epochs completed: {actual_epochs}")
        logger.info(f"Final loss: {train_losses[-1]:.6f}" if train_losses else "No loss recorded")
        if best_epoch != -1:
            logger.info(f"Best val dice: {best_val_dice:.6f} (achieved at epoch {best_epoch})")
        logger.info(f"Total training time: {int(hours)}h {int(minutes)}m {seconds:.1f}s")
        logger.info(f"Models saved to: {models_dir}")
        logger.info(f"CSV log saved: {csv_log_path}")
        logger.info(f"Loss curve saved: {plot_path}")
        logger.info("=" * 60)


def main(
    run_type="train_with_pt", crit="default", set_decay=1e-5,
    loss_params=None, resume_path=None, seed=42, epochs=50,
    use_aug=False, use_sa=False
):
    if loss_params is None:
        loss_params = {
            'tversky': {'alpha': 0.3, 'beta': 0.7},
            'tversky_hd': {'alpha': 0.3, 'beta': 0.7, 'w_tv': 0.8, 'w_hd': 0.2},
        }

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)

    criterion, crit_tag = get_criterion(crit, loss_params)
    optimizer, opt_tag = get_optimizer(model, set_decay=set_decay, lr=0.001)

    lr_strategy_tag = "SA" if use_sa else "FixedLR"
    task_name = f"{crit_tag}_{lr_strategy_tag}_{opt_tag}[Seed_{seed}]"

    if resume_path is not None:
        ep = os.path.basename(resume_path).split('.')[0].split('_')[-1]
        task_name = f"(Resume_from_ep{ep}){task_name}"
    if use_aug:
        task_name += "_Aug"
    if run_type.lower() == "debug":
        task_name = f"(Debug){task_name}"
        epochs = min(epochs, 2)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_dir_name = task_name if crit_tag else f'task_{timestamp}'
    task_dir = create_unique_dir(os.path.join(PROJECT_ROOT, 'saved_results', target_dir_name))

    train_loader, val_loader = get_dataloaders(run_type, use_aug, PROJECT_ROOT)

    train_model(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=epochs,
        device=device,
        task_dir=task_dir,
        resume_path=resume_path,
        seed=seed,
        task_name=task_name,
        use_sa=use_sa,
    )


# ==========================================
# Dynamic Task Queue Manager
# ==========================================
def get_next_task(queue_file, history_file):
    if not os.path.exists(queue_file):
        return None

    try:
        with open(queue_file, 'r', encoding='utf-8') as f:
            tasks = yaml.safe_load(f)

        if not tasks or len(tasks) == 0:
            return None

        current_task = tasks.pop(0)

        tmp_q_path = f"{queue_file}.tmp"
        with open(tmp_q_path, 'w', encoding='utf-8') as f:
            yaml.dump(tasks, f, allow_unicode=True, sort_keys=False)
        os.replace(tmp_q_path, queue_file)

        archive_task = current_task.copy()
        archive_task["_executed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        history = []
        if os.path.exists(history_file):
            try:
                with open(history_file, 'r', encoding='utf-8') as hf:
                    loaded = yaml.safe_load(hf)
                    if loaded:
                        history = loaded
            except yaml.YAMLError:
                pass

        history.append(archive_task)

        tmp_h_path = f"{history_file}.tmp"
        with open(tmp_h_path, 'w', encoding='utf-8') as hf:
            yaml.dump(history, hf, allow_unicode=True, sort_keys=False)
        os.replace(tmp_h_path, history_file)

        return current_task

    except Exception as e:
        print(f"⚠️ Failed to read task queue: {e}. Retrying in 10s...")
        time.sleep(10)
        return get_next_task(queue_file, history_file)


if __name__ == '__main__':
    QUEUE_FILE = os.path.join(PROJECT_ROOT, "logs", "tasks.yml")
    HISTORY_FILE = os.path.join(PROJECT_ROOT, "logs", "tasks_history.yml")

    logs_dir = os.path.dirname(QUEUE_FILE)
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)

    if not os.path.exists(QUEUE_FILE):
        tasks_yml_template = """# ==========================================
# Experiment Task Queue (YAML)
# 3 losses (bce, tversky, tversky_hd) x 2 LR strategies (FixedLR vs SA) x 3 seeds (42, 1024, 2026)
# ==========================================
- run_type: debug
  crit: bce
  use_sa: True
  seed: 42
  use_aug: False
  epochs: 2

# --- 1. BCE + FixedLR ---
- run_type: train_with_pt
  crit: bce
  use_sa: False
  seed: 42
  use_aug: False
  epochs: 50

- run_type: train_with_pt
  crit: bce
  use_sa: False
  seed: 1024
  use_aug: False
  epochs: 50

- run_type: train_with_pt
  crit: bce
  use_sa: False
  seed: 2026
  use_aug: False
  epochs: 50

# --- 2. BCE + SA ---
- run_type: train_with_pt
  crit: bce
  use_sa: True
  seed: 42
  use_aug: False
  epochs: 50

- run_type: train_with_pt
  crit: bce
  use_sa: True
  seed: 1024
  use_aug: False
  epochs: 50

- run_type: train_with_pt
  crit: bce
  use_sa: True
  seed: 2026
  use_aug: False
  epochs: 50

# --- 3. Tversky + FixedLR ---
- run_type: train_with_pt
  crit: tversky
  use_sa: False
  seed: 42
  use_aug: False
  epochs: 50
  loss_params: {'tversky': {'alpha': 0.3, 'beta': 0.7}}

- run_type: train_with_pt
  crit: tversky
  use_sa: False
  seed: 1024
  use_aug: False
  epochs: 50
  loss_params: {'tversky': {'alpha': 0.3, 'beta': 0.7}}

- run_type: train_with_pt
  crit: tversky
  use_sa: False
  seed: 2026
  use_aug: False
  epochs: 50
  loss_params: {'tversky': {'alpha': 0.3, 'beta': 0.7}}

# --- 4. Tversky + SA ---
- run_type: train_with_pt
  crit: tversky
  use_sa: True
  seed: 42
  use_aug: False
  epochs: 50
  loss_params: {'tversky': {'alpha': 0.3, 'beta': 0.7}}

- run_type: train_with_pt
  crit: tversky
  use_sa: True
  seed: 1024
  use_aug: False
  epochs: 50
  loss_params: {'tversky': {'alpha': 0.3, 'beta': 0.7}}

- run_type: train_with_pt
  crit: tversky
  use_sa: True
  seed: 2026
  use_aug: False
  epochs: 50
  loss_params: {'tversky': {'alpha': 0.3, 'beta': 0.7}}

# --- 5. TverskyHD + FixedLR ---
- run_type: train_with_pt
  crit: tversky_hd
  use_sa: False
  seed: 42
  use_aug: False
  epochs: 50
  loss_params: {'tversky_hd': {'alpha': 0.3, 'beta': 0.7, 'w_tv': 0.8, 'w_hd': 0.2}}

- run_type: train_with_pt
  crit: tversky_hd
  use_sa: False
  seed: 1024
  use_aug: False
  epochs: 50
  loss_params: {'tversky_hd': {'alpha': 0.3, 'beta': 0.7, 'w_tv': 0.8, 'w_hd': 0.2}}

- run_type: train_with_pt
  crit: tversky_hd
  use_sa: False
  seed: 2026
  use_aug: False
  epochs: 50
  loss_params: {'tversky_hd': {'alpha': 0.3, 'beta': 0.7, 'w_tv': 0.8, 'w_hd': 0.2}}

# --- 6. TverskyHD + SA ---
- run_type: train_with_pt
  crit: tversky_hd
  use_sa: True
  seed: 42
  use_aug: False
  epochs: 50
  loss_params: {'tversky_hd': {'alpha': 0.3, 'beta': 0.7, 'w_tv': 0.8, 'w_hd': 0.2}}

- run_type: train_with_pt
  crit: tversky_hd
  use_sa: True
  seed: 1024
  use_aug: False
  epochs: 50
  loss_params: {'tversky_hd': {'alpha': 0.3, 'beta': 0.7, 'w_tv': 0.8, 'w_hd': 0.2}}

- run_type: train_with_pt
  crit: tversky_hd
  use_sa: True
  seed: 2026
  use_aug: False
  epochs: 50
  loss_params: {'tversky_hd': {'alpha': 0.3, 'beta': 0.7, 'w_tv': 0.8, 'w_hd': 0.2}}
"""
        with open(QUEUE_FILE, 'w', encoding='utf-8') as f:
            f.write(tasks_yml_template)
        print(f"📝 {QUEUE_FILE} not found; generated default template. Please review and re-run.")
        exit(0)

    print(f"📂 Task queue monitor started. History will be archived to: {HISTORY_FILE}")
    while True:
        task_kwargs = get_next_task(QUEUE_FILE, HISTORY_FILE)

        if task_kwargs is None:
            print("\n✅ All tasks completed! The task queue is now empty.")
            break

        print("\n" + "=" * 50)
        print("▶️ Loaded next task with parameters:")
        for k, v in task_kwargs.items():
            print(f"   {k}: {v}")
        print("=" * 50 + "\n")

        main(**task_kwargs)
        time.sleep(1)
