"""
Dataset Class Distribution Visualizer
Reads YOLO-format .txt label files and plots class distribution
across train / valid / test splits.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from collections import defaultdict
from pathlib import Path


# ── Config ───────────────────────────────────────────────────────────────────
DATASET_ROOT = "dataset"   

CLASS_NAMES = [
    "cigarette",
    "closed_eyes",
    "drink_or_food",
    "hand_near_head",
    "inattentive_gaze",
    "open_mouth",
    "phone"
]

SPLIT_COLORS = {
    "train": "#4C9BE8",
    "valid": "#56C596",
    "test":  "#F4845F"
}

SPLITS = ["train", "valid", "test"]
# ─────────────────────────────────────────────────────────────────────────────


def count_labels(dataset_root: str) -> dict:
    """
    Walk each split's labels/ folder, read YOLO .txt files,
    and count occurrences of each class ID.

    Returns:
        {
          "train": {0: 412, 1: 300, ...},
          "valid": {0: 98,  1: 74,  ...},
          "test":  {0: 45,  1: 38,  ...},
        }
    """
    counts = {}

    for split in SPLITS:
        labels_dir = Path(dataset_root) / split / "labels"
        split_counts = defaultdict(int)

        if not labels_dir.exists():
            print(f"⚠️  Skipping '{split}' — labels folder not found: {labels_dir}")
            counts[split] = {}
            continue

        label_files = list(labels_dir.glob("*.txt"))
        if not label_files:
            print(f"⚠️  No .txt files found in {labels_dir}")
            counts[split] = {}
            continue

        for txt_file in label_files:
            with open(txt_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    cls_id = int(line.split()[0])
                    split_counts[cls_id] += 1

        counts[split] = dict(split_counts)
        print(f"✅ {split:>6}: {sum(split_counts.values()):,} total annotations across {len(label_files):,} images")

    return counts


def build_matrix(counts: dict, class_names: list) -> np.ndarray:
    """
    Build a (num_splits x num_classes) matrix for grouped bar chart.
    Rows = splits, Cols = classes.
    """
    n_splits  = len(SPLITS)
    n_classes = len(class_names)
    matrix = np.zeros((n_splits, n_classes), dtype=int)

    for i, split in enumerate(SPLITS):
        for j in range(n_classes):
            matrix[i, j] = counts.get(split, {}).get(j, 0)

    return matrix


def plot_grouped_bar(matrix: np.ndarray, class_names: list, ax: plt.Axes):
    n_splits, n_classes = matrix.shape
    x = np.arange(n_classes)
    bar_width = 0.25
    offsets = np.linspace(-(n_splits - 1) / 2, (n_splits - 1) / 2, n_splits) * bar_width

    for i, split in enumerate(SPLITS):
        bars = ax.bar(
            x + offsets[i],
            matrix[i],
            width=bar_width,
            label=split.capitalize(),
            color=SPLIT_COLORS[split],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        # Value labels on bars
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + max(matrix.max() * 0.01, 2),
                    f"{int(h):,}",
                    ha="center", va="bottom",
                    fontsize=7.5, color="#dddddd",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=22, ha="right", fontsize=10, color="#cccccc")
    ax.set_ylabel("Annotation Count", color="#cccccc", fontsize=11)
    ax.set_title("Class Distribution per Split", fontsize=13, fontweight="bold", color="white", pad=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.legend(fontsize=10, facecolor="#2a2a2a", labelcolor="white", edgecolor="#444")
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)


def plot_stacked_bar(matrix: np.ndarray, class_names: list, ax: plt.Axes):
    x = np.arange(len(class_names))
    bottoms = np.zeros(len(class_names))

    for i, split in enumerate(SPLITS):
        ax.bar(
            x,
            matrix[i],
            bottom=bottoms,
            label=split.capitalize(),
            color=SPLIT_COLORS[split],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        bottoms += matrix[i]

    # Total label on top
    for j, total in enumerate(bottoms):
        if total > 0:
            ax.text(
                x[j], total + matrix.max() * 0.01,
                f"{int(total):,}",
                ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color="white",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=22, ha="right", fontsize=10, color="#cccccc")
    ax.set_ylabel("Total Annotations", color="#cccccc", fontsize=11)
    ax.set_title("Stacked Total per Class", fontsize=13, fontweight="bold", color="white", pad=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.legend(fontsize=10, facecolor="#2a2a2a", labelcolor="white", edgecolor="#444")
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)


def plot_split_pie(counts: dict, ax: plt.Axes):
    """Pie chart: total annotations per split."""
    totals = {split: sum(counts.get(split, {}).values()) for split in SPLITS}
    labels = [f"{s.capitalize()}\n{v:,}" for s, v in totals.items()]
    colors = [SPLIT_COLORS[s] for s in SPLITS]
    explode = [0.04] * len(SPLITS)

    wedges, texts, autotexts = ax.pie(
        list(totals.values()),
        labels=labels,
        colors=colors,
        explode=explode,
        autopct="%1.1f%%",
        startangle=140,
        textprops={"color": "white", "fontsize": 9},
        wedgeprops={"edgecolor": "#1e1e2e", "linewidth": 1.5},
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color("white")

    ax.set_title("Split Proportions", fontsize=13, fontweight="bold", color="white", pad=12)


def plot_imbalance_heatmap(matrix: np.ndarray, class_names: list, ax: plt.Axes):
    """
    Heatmap of class distribution normalized per split.
    Helps spot imbalance — if one class is very light vs others, it's underrepresented.
    """
    # Normalize each split row to sum to 1
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    normalized = matrix / row_sums * 100  # percentage per split

    im = ax.imshow(normalized, cmap="YlOrRd", aspect="auto", vmin=0)
    plt.colorbar(im, ax=ax, label="% of split annotations", shrink=0.8)

    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha="right", fontsize=9, color="#cccccc")
    ax.set_yticks(range(len(SPLITS)))
    ax.set_yticklabels([s.capitalize() for s in SPLITS], fontsize=10, color="#cccccc")
    ax.set_title("Class Balance Heatmap (% per split)", fontsize=13, fontweight="bold", color="white", pad=12)

    # Cell annotations
    for i in range(len(SPLITS)):
        for j in range(len(class_names)):
            val = normalized[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    fontsize=8, color="black" if val > 40 else "white")

    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")


def print_summary_table(counts: dict, class_names: list, matrix: np.ndarray):
    """Print a clean summary table to console."""
    col_w = 20
    print("\n" + "="*75)
    print(f"{'CLASS':<{col_w}} {'TRAIN':>10} {'VALID':>10} {'TEST':>10} {'TOTAL':>10}")
    print("-"*75)
    for j, cls in enumerate(class_names):
        train = matrix[0][j]
        valid = matrix[1][j]
        test  = matrix[2][j]
        total = train + valid + test
        print(f"{cls:<{col_w}} {train:>10,} {valid:>10,} {test:>10,} {total:>10,}")
    print("-"*75)
    totals = matrix.sum(axis=1)
    print(f"{'TOTAL':<{col_w}} {totals[0]:>10,} {totals[1]:>10,} {totals[2]:>10,} {matrix.sum():>10,}")
    print("="*75 + "\n")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Scanning dataset: {DATASET_ROOT}\n")
    counts = count_labels(DATASET_ROOT)
    matrix = build_matrix(counts, CLASS_NAMES)
    print_summary_table(counts, CLASS_NAMES, matrix)

    # ── Plot ──
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.patch.set_facecolor("#1e1e2e")
    for ax in axes.flat:
        ax.set_facecolor("#2a2a3e")

    plot_grouped_bar(matrix,  CLASS_NAMES, axes[0, 0])
    plot_stacked_bar(matrix,  CLASS_NAMES, axes[0, 1])
    plot_split_pie(counts,                 axes[1, 0])
    plot_imbalance_heatmap(matrix, CLASS_NAMES, axes[1, 1])

    fig.suptitle(
        "Dataset Class Distribution Analysis",
        fontsize=16, fontweight="bold", color="white", y=1.01
    )
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print("✅ Saved: class_distribution.png")
    plt.show()