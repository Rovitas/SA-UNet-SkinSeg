# -*- coding: utf-8 -*-
import math
import os
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

code_root = Path(__file__).resolve().parents[1]
sys.path.append(str(code_root))

from train.my_dataset import MYDataset
from train.my_model import UNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TITLE_FONT_SIZE = 16
CELL_SIZE = 3.5

GT_CONTOUR_COLOR = '#00FF00'
GT_CONTOUR_LINEWIDTH = 4
GT_CONTOUR_ALPHA = 0.7
SHOW_GT_SUBPLOT = True

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def get_auto_grid(n_items):
    """Compute grid dimensions (rows, cols) closest to square root such that r * c == n_items."""
    r = math.floor(math.sqrt(n_items))
    while n_items % r != 0:
        r -= 1
    c = n_items // r
    return r, c


def load_selected_models(experiments_dict, results_base_dir):
    models = {}
    for display_name, exact_folder_name in experiments_dict.items():
        model_path = os.path.join(results_base_dir, exact_folder_name, "models", "best_model.pth")
        if os.path.exists(model_path):
            print(f"Loading {display_name}: {model_path}")
            model = UNet().to(DEVICE)
            model.load_state_dict(
                torch.load(model_path, map_location=DEVICE, weights_only=True)['model_state_dict']
            )
            model.eval()
            models[display_name] = model
        else:
            print(f"❌ Warning: Model checkpoint not found: {model_path}")
    return models


def plot_qualitative_comparison(
    original_img, ground_truth, preds_dict, save_path,
    n_rows=None, n_cols=None, show_gt=SHOW_GT_SUBPLOT
):
    items = [('Original Image', np.clip(original_img, 0, 1), None)]

    if show_gt:
        items.append(('Ground Truth', ground_truth, 'gray'))

    items.extend([(f'{name}', pred, 'gray') for name, pred in preds_dict.items()])

    total_items = len(items)
    if n_rows is None or n_cols is None:
        n_rows, n_cols = get_auto_grid(total_items)

    if total_items > n_rows * n_cols:
        print(f"⚠️ Warning: Number of panels ({total_items}) exceeds grid capacity ({n_rows}x{n_cols}). Extra panels will be omitted.")
        items = items[:n_rows * n_cols]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * CELL_SIZE, n_rows * CELL_SIZE + 1.8))
    axes = np.atleast_1d(axes).flatten()

    for i in range(n_rows * n_cols):
        ax = axes[i]
        if i < len(items):
            title, img, cmap = items[i]
            ax.set_title(title, fontsize=TITLE_FONT_SIZE, fontweight='bold', pad=10)
            ax.imshow(img, cmap=cmap)

            if title != 'Ground Truth':
                ax.contour(
                    ground_truth,
                    levels=[0.5],
                    colors=[GT_CONTOUR_COLOR],
                    linewidths=GT_CONTOUR_LINEWIDTH,
                    alpha=GT_CONTOUR_ALPHA,
                )
            ax.axis('off')
        else:
            ax.axis('off')

    gt_patch = mpatches.Patch(color=GT_CONTOUR_COLOR, label='Ground Truth Contour')

    plt.tight_layout(w_pad=0.2, h_pad=1.0)
    fig.subplots_adjust(bottom=0.08)
    fig.legend(handles=[gt_patch], loc='lower center', ncol=1, bbox_to_anchor=(0.5, 0.02), fontsize=14)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def run_qualitative_pipeline(
    test_loader, models_dict, save_dir, grid_rows=None, grid_cols=None,
    max_samples=None, target_ids=None, file_prefix=""
):
    if not models_dict:
        print("❌ Error: No valid models loaded.")
        return

    os.makedirs(save_dir, exist_ok=True)
    processed_count = 0

    with torch.no_grad():
        for idx, (images, labels) in enumerate(test_loader):
            sample_name = test_loader.dataset.sample_ids[idx]

            if target_ids is not None:
                if (idx not in target_ids) and (sample_name not in target_ids):
                    continue
            else:
                if max_samples is not None and processed_count >= max_samples:
                    print(f"\n⏹ Reached maximum output limit ({max_samples} images). Stopping.")
                    break

            images, labels = images.to(DEVICE), labels.to(DEVICE)

            current_preds = {}
            for name, model in models_dict.items():
                logits = model(images)[0]
                probs = torch.sigmoid(logits).cpu().numpy().squeeze()
                current_preds[name] = (probs >= 0.5).astype(np.float32)

            raw_img = images[0].cpu().numpy().transpose(1, 2, 0)
            gt_mask = labels[0].cpu().numpy().squeeze()

            filename = f'comparison_{file_prefix}{sample_name}.png'
            save_name = os.path.join(save_dir, filename)
            plot_qualitative_comparison(
                raw_img, gt_mask, current_preds, save_name, grid_rows, grid_cols
            )

            print(f"✅ Saved: {filename}")
            processed_count += 1


def main(
    experiments_dict, test_img_dir, result_root, save_folder,
    grid_rows=1, grid_cols=4, max_amount=None, choose_img_id=None, file_prefix=""
):
    transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    test_set = MYDataset(base_dir=test_img_dir, transform=transform)
    loader = DataLoader(test_set, batch_size=1, shuffle=False)

    if choose_img_id is None:
        choose_img_id = ['IMD284', 'IMD410', 'IMD424']

    print("⏳ Loading selected models...")
    active_models = load_selected_models(experiments_dict, result_root)

    print("\n🚀 Starting qualitative comparison...")
    run_qualitative_pipeline(
        test_loader=loader,
        models_dict=active_models,
        save_dir=save_folder,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        max_samples=max_amount,
        target_ids=choose_img_id,
        file_prefix=file_prefix,
    )
    print(f"\n🎉 Qualitative comparison finished! Check output folder: {save_folder}\n")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    TEST_DIR = os.path.join(PROJECT_ROOT, "images_split", "test")
    RESULTS_ROOT = os.path.join(PROJECT_ROOT, "saved_results")
    SAVE_DIR = os.path.join(PROJECT_ROOT, "compare_img", "SA_vs_FixedLR")

    MAX_OUTPUT_IMAGES = None
    TARGET_IMAGE_IDS = ['IMD284', 'IMD410', 'IMD424']
    SEED_TAG = "Seed_42"

    # 1x4 horizontal layout: Original Image | Ground Truth | Fixed LR | Simulated Annealing
    EXPERIMENTS_CONFIG = {
        'bce': {
            'experiments': {
                'Fixed LR': f"BCELoss_FixedLR_AdamW_wd_1e-05[{SEED_TAG}]",
                'Simulated Annealing': f"BCELoss_SA_AdamW_wd_1e-05[{SEED_TAG}]",
            },
            'prefix': 'BCE_',
            'rows': 1,
            'cols': 4,
        },
        'tversky': {
            'experiments': {
                'Fixed LR': f"TverskyLoss(a0.3_b0.7)_FixedLR_AdamW_wd_1e-05[{SEED_TAG}]",
                'Simulated Annealing': f"TverskyLoss(a0.3_b0.7)_SA_AdamW_wd_1e-05[{SEED_TAG}]",
            },
            'prefix': 'Tversky_',
            'rows': 1,
            'cols': 4,
        },
        'tversky_hd': {
            'experiments': {
                'Fixed LR': f"TverskyHD(a0.3_b0.7w0.8_0.2)_FixedLR_AdamW_wd_1e-05[{SEED_TAG}]",
                'Simulated Annealing': f"TverskyHD(a0.3_b0.7w0.8_0.2)_SA_AdamW_wd_1e-05[{SEED_TAG}]",
            },
            'prefix': 'TverskyHD_',
            'rows': 1,
            'cols': 4,
        },
    }

    # Run comparison for all 3 loss functions sequentially, or specify a subset
    MODES_TO_RUN = ['bce', 'tversky', 'tversky_hd']

    for mode in MODES_TO_RUN:
        if mode not in EXPERIMENTS_CONFIG:
            print(f"⚠️ Unknown experiment mode: {mode}")
            continue
        config = EXPERIMENTS_CONFIG[mode]
        print(f"=== Mode: {mode} (FixedLR vs SA) ===")
        main(
            experiments_dict=config['experiments'],
            test_img_dir=TEST_DIR,
            result_root=RESULTS_ROOT,
            save_folder=SAVE_DIR,
            grid_rows=config['rows'],
            grid_cols=config['cols'],
            max_amount=MAX_OUTPUT_IMAGES,
            choose_img_id=TARGET_IMAGE_IDS,
            file_prefix=config['prefix'],
        )
