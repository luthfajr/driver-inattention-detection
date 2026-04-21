"""
Bounding Box Analysis
Plots: bbox size distribution + bbox center heatmap
across train / valid / test splits.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict


# ── Config ───────────────────────────────────────────────────────────────────
DATASET_ROOT = "dataset"

CLASS_NAMES = [
    "cigarette",
    "closed_eyes",
    "drink_or_food",
    "hand_near_head",
    "inattentive_gaze",
    "open_mouth",
    "phone",
]

SPLITS = ["train", "valid", "test"]

SPLIT_COLORS = {
    "train": "#4C9BE8",
    "valid": "#56C596",
    "test":  "#F4845F",
}

CLASS_COLORS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
    "#FFEAA7", "#DDA0DD", "#98D8C8",
]
# ─────────────────────────────────────────────────────────────────────────────


def load_all_boxes(dataset_root: str) -> dict:
    """
    Load all YOLO bounding boxes from all splits.

    Returns:
        {
          "all":   [(cx, cy, w, h, cls_id, split), ...],
          "train": [(cx, cy, w, h, cls_id), ...],
          "valid": [...],
          "test":  [...],
          "by_class": {cls_id: [(cx, cy, w, h), ...], ...}
        }
    """
    data = {
        "all": [],
        "by_split": defaultdict(list),
        "by_class": defaultdict(list),
    }

    for split in SPLITS:
        labels_dir = Path(dataset_root) / split / "labels"
        if not labels_dir.exists():
            print(f"⚠️  Skipping '{split}' — not found: {labels_dir}")
            continue

        files = list(labels_dir.glob("*.txt"))
        for txt in files:
            with open(txt) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    entry = (cx, cy, w, h, cls_id)
                    data["all"].append((*entry, split))
                    data["by_split"][split].append((cx, cy, w, h, cls_id))
                    data["by_class"][cls_id].append((cx, cy, w, h))

        total = len(data["by_split"][split])
        print(f"✅ {split:>6}: {total:,} boxes loaded")

    print(f"   {'TOTAL':>6}: {len(data['all']):,} boxes\n")
    return data


# ── Plot 1: BBox Size Scatter (w vs h) per split ─────────────────────────────

def plot_size_scatter(data: dict, ax: plt.Axes):
    for split in SPLITS:
        boxes = data["by_split"][split]
        if not boxes:
            continue
        ws = [b[2] for b in boxes]
        hs = [b[3] for b in boxes]
        ax.scatter(ws, hs,
                   alpha=0.15, s=6,
                   color=SPLIT_COLORS[split],
                   label=split.capitalize(), zorder=3)

    ax.set_xlabel("Bbox Width (normalized)", color="#cccccc")
    ax.set_ylabel("Bbox Height (normalized)", color="#cccccc")
    ax.set_title("BBox Size Distribution (W vs H)", fontsize=12,
                 fontweight="bold", color="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axvline(0.5, color="#555", linestyle="--", linewidth=0.8)
    ax.axhline(0.5, color="#555", linestyle="--", linewidth=0.8)
    ax.legend(fontsize=9, facecolor="#2a2a2a", labelcolor="white", edgecolor="#444",
              markerscale=3)
    ax.grid(linestyle="--", alpha=0.2)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")


# ── Plot 2: BBox Area Distribution (histogram per split) ─────────────────────

def plot_area_histogram(data: dict, ax: plt.Axes):
    bins = np.linspace(0, 0.5, 60)  # cap at 0.5 (50% of image) for readability

    for split in SPLITS:
        boxes = data["by_split"][split]
        if not boxes:
            continue
        areas = [b[2] * b[3] for b in boxes]
        ax.hist(areas, bins=bins,
                alpha=0.55,
                color=SPLIT_COLORS[split],
                label=split.capitalize(),
                edgecolor="none", zorder=3)

    ax.set_xlabel("BBox Area (w × h, normalized)", color="#cccccc")
    ax.set_ylabel("Count", color="#cccccc")
    ax.set_title("BBox Area Distribution", fontsize=12,
                 fontweight="bold", color="white")
    ax.legend(fontsize=9, facecolor="#2a2a2a", labelcolor="white", edgecolor="#444")
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    # Annotate median
    all_areas = [b[2] * b[3] for b in data["all"]]
    median_area = np.median(all_areas)
    ax.axvline(median_area, color="white", linestyle=":", linewidth=1.2)
    ax.text(median_area + 0.005, ax.get_ylim()[1] * 0.85,
            f"Median\n{median_area:.4f}",
            color="white", fontsize=8)


# ── Plot 3: Per-Class BBox Size Box Plot ─────────────────────────────────────

def plot_per_class_size(data: dict, class_names: list, ax: plt.Axes):
    areas_per_class = []
    labels = []

    for cls_id, name in enumerate(class_names):
        boxes = data["by_class"].get(cls_id, [])
        if boxes:
            areas = [b[2] * b[3] for b in boxes]
            areas_per_class.append(areas)
            labels.append(f"{name}\n(n={len(areas):,})")
        else:
            areas_per_class.append([0])
            labels.append(f"{name}\n(n=0)")

    bp = ax.boxplot(
        areas_per_class,
        vert=True,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(marker=".", markersize=2, alpha=0.3),
        medianprops=dict(color="white", linewidth=1.5),
        whiskerprops=dict(color="#aaaaaa"),
        capprops=dict(color="#aaaaaa"),
        boxprops=dict(linewidth=1.2),
    )

    for patch, color in zip(bp["boxes"], CLASS_COLORS[:len(class_names)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=7.5, color="#cccccc")
    ax.set_ylabel("BBox Area (w × h)", color="#cccccc")
    ax.set_title("BBox Size per Class", fontsize=12,
                 fontweight="bold", color="white")
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")


# ── Plot 4: Overall Center Heatmap ───────────────────────────────────────────

def plot_center_heatmap(data: dict, ax: plt.Axes, resolution: int = 100):
    heatmap = np.zeros((resolution, resolution))

    for entry in data["all"]:
        cx, cy = entry[0], entry[1]
        xi = min(int(cx * resolution), resolution - 1)
        yi = min(int(cy * resolution), resolution - 1)
        heatmap[yi, xi] += 1

    # Smooth slightly with gaussian
    from scipy.ndimage import gaussian_filter
    heatmap = gaussian_filter(heatmap, sigma=2)

    im = ax.imshow(
        heatmap,
        cmap="inferno",
        origin="upper",
        extent=[0, 1, 1, 0],
        aspect="auto",
        interpolation="bilinear",
    )
    plt.colorbar(im, ax=ax, label="Density", shrink=0.85)

    # Crosshair at image center
    ax.axvline(0.5, color="white", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axhline(0.5, color="white", linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xlabel("X (normalized)", color="#cccccc")
    ax.set_ylabel("Y (normalized)", color="#cccccc")
    ax.set_title("BBox Center Heatmap (All Classes)", fontsize=12,
                 fontweight="bold", color="white")
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")


# ── Plot 5: Per-Class Center Heatmap Grid ────────────────────────────────────

def plot_per_class_heatmaps(data: dict, class_names: list, resolution: int = 80):
    from scipy.ndimage import gaussian_filter

    n = len(class_names)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
    fig.patch.set_facecolor("#1e1e2e")
    axes = axes.flat

    for cls_id, name in enumerate(class_names):
        ax = axes[cls_id]
        ax.set_facecolor("#2a2a3e")

        boxes = data["by_class"].get(cls_id, [])
        heatmap = np.zeros((resolution, resolution))

        for b in boxes:
            cx, cy = b[0], b[1]
            xi = min(int(cx * resolution), resolution - 1)
            yi = min(int(cy * resolution), resolution - 1)
            heatmap[yi, xi] += 1

        if heatmap.max() > 0:
            heatmap = gaussian_filter(heatmap, sigma=2)

        ax.imshow(
            heatmap,
            cmap="inferno",
            origin="upper",
            extent=[0, 1, 1, 0],
            aspect="auto",
            interpolation="bilinear",
        )
        ax.axvline(0.5, color="white", linestyle="--", linewidth=0.6, alpha=0.4)
        ax.axhline(0.5, color="white", linestyle="--", linewidth=0.6, alpha=0.4)
        ax.set_title(f"{name}\n(n={len(boxes):,})",
                     fontsize=9, color="white", fontweight="bold")
        ax.tick_params(colors="#aaaaaa", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

    # Hide unused axes
    for i in range(n, rows * cols):
        axes[i].set_visible(False)

    fig.suptitle("BBox Center Heatmap — Per Class",
                 fontsize=14, fontweight="bold", color="white", y=1.01)
    plt.tight_layout()
    plt.savefig("bbox_center_heatmap_per_class.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("✅ Saved: bbox_center_heatmap_per_class.png")
    plt.show()


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Check scipy
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        print("Installing scipy...")
        os.system("pip install scipy -q")

    print(f"Scanning: {DATASET_ROOT}\n")
    data = load_all_boxes(DATASET_ROOT)

    if not data["all"]:
        print("❌ No boxes found. Check your DATASET_ROOT path.")
        exit()

    # ── Figure 1: Size Analysis (2x2) ──
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.patch.set_facecolor("#1e1e2e")
    for ax in axes.flat:
        ax.set_facecolor("#2a2a3e")

    plot_size_scatter(data,              axes[0, 0])
    plot_area_histogram(data,            axes[0, 1])
    plot_per_class_size(data, CLASS_NAMES, axes[1, 0])
    plot_center_heatmap(data,            axes[1, 1])

    fig.suptitle("Bounding Box Analysis", fontsize=16,
                 fontweight="bold", color="white", y=1.01)
    plt.tight_layout()
    plt.savefig("bbox_analysis.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("✅ Saved: bbox_analysis.png")
    plt.show()

    # ── Figure 2: Per-class center heatmaps ──
    plot_per_class_heatmaps(data, CLASS_NAMES)