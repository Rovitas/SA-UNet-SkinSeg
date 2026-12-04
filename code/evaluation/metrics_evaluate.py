# -*- coding: utf-8 -*-
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import auc, precision_recall_curve
from torch.utils.data import DataLoader

code_root = Path(__file__).resolve().parents[1]
sys.path.append(str(code_root))

from train.my_dataset import MYDataset
from train.my_model import UNet


# ================= Core Metric Computation =================
def get_boundary(binary_mask):
    return binary_mask - binary_erosion(binary_mask)


def average_surface_distance(pred, target):
    n = pred.shape[0]
    asd_distances = []
    for b in range(n):
        pred_b = (pred[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
        target_b = (target[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
        pred_bound, target_bound = get_boundary(pred_b), get_boundary(target_b)

        if pred_bound.sum() == 0 and target_bound.sum() == 0:
            asd_distances.append(0.0)
            continue
        elif pred_bound.sum() == 0 or target_bound.sum() == 0:
            asd_distances.append(np.sqrt(pred_b.shape[0] ** 2 + pred_b.shape[1] ** 2))
            continue

        target_dist = distance_transform_edt(1 - target_bound)
        pred_dist = distance_transform_edt(1 - pred_bound)
        asd = (
            target_dist[pred_bound.astype(bool)].mean()
            + pred_dist[target_bound.astype(bool)].mean()
        ) / 2.0
        asd_distances.append(asd)
    return float(np.mean(asd_distances))


def boundary_f1_score(pred, target, threshold=0.5):
    n = pred.shape[0]
    bf_scores = []
    for b in range(n):
        pred_b = (pred[b, 0] > threshold).cpu().numpy().astype(np.uint8)
        target_b = (target[b, 0] > threshold).cpu().numpy().astype(np.uint8)
        p_bound, t_bound = get_boundary(pred_b), get_boundary(target_b)

        if p_bound.sum() == 0 and t_bound.sum() == 0:
            bf_scores.append(1.0)
            continue
        elif p_bound.sum() == 0 or t_bound.sum() == 0:
            bf_scores.append(0.0)
            continue

        intersection = np.logical_and(p_bound, t_bound).sum()
        precision = intersection / p_bound.sum() if p_bound.sum() > 0 else 0.0
        recall = intersection / t_bound.sum() if t_bound.sum() > 0 else 0.0
        bf_scores.append(
            2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        )
    return float(np.mean(bf_scores))


def calculate_metrics(pred, target, eps=1e-6):
    probs = torch.sigmoid(pred) if pred.min() < 0 or pred.max() > 1 else pred
    pred_binary, target_binary = (probs >= 0.5).float(), (target >= 0.5).float()
    pred_flat, target_flat = pred_binary.flatten(), target_binary.flatten()

    tp = (pred_flat * target_flat).sum()
    tn = ((1 - pred_flat) * (1 - target_flat)).sum()
    fp = (pred_flat * (1 - target_flat)).sum()
    fn = ((1 - pred_flat) * target_flat).sum()

    try:
        p_curve, r_curve, _ = precision_recall_curve(
            target_flat.cpu().numpy(), probs.flatten().cpu().numpy()
        )
        pr_auc = float(auc(r_curve, p_curve))
    except Exception:
        pr_auc = float('nan')

    return {
        'DSC': ((2.0 * tp + eps) / (pred_flat.sum() + target_flat.sum() + eps)).item(),
        'IoU': ((tp + eps) / (pred_flat.sum() + target_flat.sum() - tp + eps)).item(),
        'Accuracy': ((tp + tn) / (tp + tn + fp + fn + eps)).item(),
        'Recall': (tp / (tp + fn + eps)).item(),
        'Precision': (tp / (tp + fp + eps)).item(),
        'PR_AUC': pr_auc,
        'ASD': average_surface_distance(pred_binary, target_binary),
        'Boundary_F1': boundary_f1_score(pred_binary, target_binary),
    }


def evaluate_single_model(model_path, val_loader, device):
    model = UNet().to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    criterion = nn.BCEWithLogitsLoss()
    total_loss, total_samples = 0.0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            total_loss += criterion(outputs, labels).item() * inputs.size(0)
            total_samples += inputs.size(0)
            all_preds.append(outputs.cpu())
            all_labels.append(labels.cpu())

    metrics = calculate_metrics(torch.cat(all_preds, dim=0), torch.cat(all_labels, dim=0))
    metrics['Val_Loss'] = total_loss / total_samples
    return metrics


def discover_experiments(results_base_dir):
    """Automatically discover all experiment folders under saved_results containing models/best_model.pth."""
    if not os.path.exists(results_base_dir):
        return []

    valid_exps = []
    for entry in sorted(os.listdir(results_base_dir)):
        exp_dir = os.path.join(results_base_dir, entry)
        best_model_path = os.path.join(exp_dir, "models", "best_model.pth")
        if os.path.isdir(exp_dir) and os.path.exists(best_model_path):
            valid_exps.append((entry, best_model_path))
    return valid_exps


def strip_seed_suffix(exp_name):
    """Strip the [Seed_XX] suffix to group repeated runs by experiment configuration."""
    return re.sub(r'\[Seed_\d+\]', '', exp_name).strip()


# ================= Evaluation Pipeline =================
if __name__ == '__main__':
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    TEST_DIR = os.path.join(PROJECT_ROOT, "images_split", "test")
    RESULTS_BASE_DIR = os.path.join(PROJECT_ROOT, "saved_results")
    METRICS_DIR = os.path.join(PROJECT_ROOT, "calcuMetrics")
    os.makedirs(METRICS_DIR, exist_ok=True)

    ALL_RUNS_CSV = os.path.join(METRICS_DIR, "all_runs_metrics.csv")
    SUMMARY_CSV = os.path.join(METRICS_DIR, "summary_mean_std.csv")

    experiments = discover_experiments(RESULTS_BASE_DIR)
    if not experiments:
        print(f"⚠️ No valid experiment directories with models/best_model.pth found under {RESULTS_BASE_DIR}.")
        sys.exit(0)

    transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    test_dataset = MYDataset(base_dir=TEST_DIR, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=2)

    metric_keys = [
        ('Val Loss', 'Val_Loss'),
        ('Dice (DSC)', 'DSC'),
        ('IoU', 'IoU'),
        ('Accuracy', 'Accuracy'),
        ('Recall', 'Recall'),
        ('Precision', 'Precision'),
        ('PR-AUC', 'PR_AUC'),
        ('ASD', 'ASD'),
        ('Boundary F1 Score', 'Boundary_F1'),
    ]
    fieldnames = ['Experiment'] + [col for col, _ in metric_keys]

    print(f"🔍 Discovered {len(experiments)} valid experiments. Starting batch evaluation...\n" + "=" * 60)

    grouped_results = defaultdict(list)

    with open(ALL_RUNS_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for exp_name, m_path in experiments:
            try:
                metrics = evaluate_single_model(m_path, test_loader, DEVICE)
                grouped_results[strip_seed_suffix(exp_name)].append(metrics)

                row_dict = {'Experiment': exp_name}
                for col, key in metric_keys:
                    val = metrics[key]
                    row_dict[col] = f"{val:.4f}" if not np.isnan(val) else "N/A"

                writer.writerow(row_dict)
                f.flush()

                pr_auc_str = row_dict['PR-AUC']
                print(
                    f"Experiment: {exp_name}\n"
                    f"Val Loss: {metrics['Val_Loss']:.4f} | Dice (DSC): {metrics['DSC']:.4f} | IoU: {metrics['IoU']:.4f}\n"
                    f"Accuracy: {metrics['Accuracy']:.4f} | Recall: {metrics['Recall']:.4f} | Precision: {metrics['Precision']:.4f}\n"
                    f"PR-AUC: {pr_auc_str} | ASD: {metrics['ASD']:.4f} | Bound-F1: {metrics['Boundary_F1']:.4f}\n"
                    + "-" * 60
                )
            except Exception as e:
                print(f"❌ Error evaluating {exp_name}: {str(e)}\n" + "-" * 60)

    # Export grouped Mean ± Std summary table
    summary_fields = ['Experiment Group', 'Runs'] + [col for col, _ in metric_keys]
    with open(SUMMARY_CSV, 'w', newline='', encoding='utf-8-sig') as sf:
        s_writer = csv.DictWriter(sf, fieldnames=summary_fields)
        s_writer.writeheader()

        for group_name, runs in grouped_results.items():
            summary_row = {'Experiment Group': group_name, 'Runs': len(runs)}
            for col, key in metric_keys:
                vals = [r[key] for r in runs if not np.isnan(r[key])]
                if not vals:
                    summary_row[col] = "N/A"
                elif len(vals) == 1:
                    summary_row[col] = f"{vals[0]:.4f} ± 0.0000"
                else:
                    mean_v = float(np.mean(vals))
                    std_v = float(np.std(vals, ddof=1))
                    summary_row[col] = f"{mean_v:.4f} ± {std_v:.4f}"
            s_writer.writerow(summary_row)

    print("\n🎉 Evaluation completed!")
    print(f"📄 Per-run metrics saved to: {ALL_RUNS_CSV}")
    print(f"📊 Grouped Mean ± Std summary saved to: {SUMMARY_CSV}")
