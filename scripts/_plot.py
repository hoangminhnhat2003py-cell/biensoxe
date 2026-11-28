"""Tiện ích vẽ hình cho báo cáo."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {
    "baseline_otsu": "#c0392b",
    "proposed": "#1f6fb2",
    "proposed_v1": "#5dade2",
    "ablation_gauss": "#8e6bbf",
    "ref_sauvola": "#2e8b57",
    "ref_clahe": "#d68910",
    "proposed_no_format": "#7fa7cf",
    "closing_sauvola": "#b03a9b",
}


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_grid(images: list[list[np.ndarray]], row_titles: list[str], col_titles: list[str], path: Path, cell=2.2):
    """Lưới ảnh: images[hàng][cột] (xám hoặc BGR)."""
    nr, nc = len(images), max(len(r) for r in images)
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc * 1.35, cell * nr), squeeze=False)
    for i, row in enumerate(images):
        for j in range(nc):
            ax = axes[i][j]
            ax.axis("off")
            if i == 0 and j < len(col_titles):
                ax.set_title(col_titles[j], fontsize=8)
            if j >= len(row) or row[j] is None:
                continue
            im = row[j]
            if im.ndim == 3:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            if i == 0 and j < len(col_titles):
                ax.set_title(col_titles[j], fontsize=8)
        axes[i][0].text(-0.05, 0.5, row_titles[i], transform=axes[i][0].transAxes, ha="right", va="center", fontsize=8)
    fig.tight_layout()
    save(fig, path)
