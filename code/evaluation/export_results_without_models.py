"""
Create a lightweight copy of `saved_results/` without `models/` or weight files
(`saved_results_no_models/`) for fast download from Google Drive.
"""

import shutil
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    src_dir = project_root / "saved_results"
    dst_dir = project_root / "saved_results_no_models"

    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns("models", "*.pth", "*.pt", "*.ckpt", "__pycache__"),
    )

    files = [p for p in dst_dir.rglob("*") if p.is_file()]
    size_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    print(f"[DONE] Copied {len(files)} files ({size_mb:.2f} MB) -> {dst_dir}")


if __name__ == "__main__":
    main()
