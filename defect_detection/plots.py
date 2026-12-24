"""Figures: heatmaps, AUROC bars, ROC curves and the training loss of FastFlow."""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .config import CATEGORIES, METHODS
from .data import list_images, load_image, load_mask, resize

COLORS = {"classical": "#7D8590", "padim": "#0A9BDC", "patchcore": "#1A4273", "fastflow": "#E8590C"}
GREY = "#59636E"
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#D1D9E0", "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "grid.color": "#E6EAEF",
})


def save(fig, folder, name):
    Path(folder).mkdir(parents=True, exist_ok=True)
    path = Path(folder) / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def draw_heatmap(image, anomaly_map, map_range):
    """Draw an anomaly map on top of the image: normal areas stay grey, anomalous areas turn yellow and red.

    map_range = (low, high): values below `low` get no colour, values above `high` are fully red.
    """
    low, high = map_range
    heat = np.clip((anomaly_map - low) / (high - low + 1e-9), 0, 1)
    heat = cv2.resize(heat.astype(np.float32), (image.shape[1], image.shape[0]))
    grey = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB) / 255
    alpha = 0.8 * heat[..., None]
    return np.uint8(255 * ((1 - alpha) * grey + alpha * plt.get_cmap("autumn_r")(heat)[..., :3]))


def plot_heatmaps(runs, category, data_dir, folder):
    """Example test images of one category with the true defect and the anomaly map of every method."""
    paths = list_images(data_dir, category)[1].set_index("key").path
    keys = list(runs[0]["example_keys"])
    titles = ["Image", "True defect"] + [METHODS[run["method"]] for run in runs]
    fig, axes = plt.subplots(len(keys), len(titles), figsize=(2.1 * len(titles), 2.2 * len(keys)), squeeze=False,
                             layout="constrained")
    for row, key in enumerate(keys):
        image = resize(load_image(paths[key]))
        pictures = [image, load_mask(data_dir, category, key)]
        pictures += [draw_heatmap(image, run["example_maps"][row], run["map_range"]) for run in runs]
        for ax, picture, title in zip(axes[row], pictures, titles):
            ax.imshow(picture, cmap="gray")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=11, loc="center")
        axes[row, 0].set_ylabel(key.split("/")[0].replace("_", " "), fontsize=10)
    return save(fig, folder, f"heatmaps_{category}")


def plot_auroc(runs, metric, title, folder):
    """Grouped bars: one group per category, one bar per method."""
    categories = [c for c in CATEGORIES if any(run["category"] == c for run in runs)]
    methods = [m for m in METHODS if any(run["method"] == m for run in runs)]
    values = {(run["method"], run["category"]): run[metric] for run in runs}
    fig, ax = plt.subplots(figsize=(3 + 2.2 * len(categories), 4.2))
    for i, method in enumerate(methods):
        x = np.arange(len(categories)) + (i - (len(methods) - 1) / 2) * 0.2
        bars = ax.bar(x, [values.get((method, c), np.nan) for c in categories], 0.18, color=COLORS[method], label=METHODS[method])
        ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=2)
    ax.axhline(50, color=GREY, linewidth=1.2, linestyle=(0, (4, 4)))
    ax.text(1.01, 50, "random\nguess", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=GREY)
    ax.set(ylim=(0, 108), ylabel="AUROC (%)")
    ax.set_xticks(range(len(categories)), categories)
    ax.set_title(title, pad=28)
    ax.grid(axis="y")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=10)
    return save(fig, folder, metric)


def plot_roc(runs, folder):
    """ROC curves of the image-level decision, one plot per category."""
    categories = [c for c in CATEGORIES if any(run["category"] == c for run in runs)]
    fig, axes = plt.subplots(1, len(categories), figsize=(4.4 * len(categories), 4.2), squeeze=False)
    for ax, category in zip(axes[0], categories):
        ax.plot([0, 100], [0, 100], color=GREY, linewidth=1.2, linestyle=(0, (4, 4)))
        for run in (run for run in runs if run["category"] == category):
            false_alarms, found, _ = roc_curve(run["labels"], run["scores"])
            ax.plot(100 * false_alarms, 100 * found, color=COLORS[run["method"]], linewidth=2,
                    label=f"{METHODS[run['method']]} ({run['image_auroc']:.1f})")
        ax.set(title=category, xlabel="False alarms (% of the good images)", aspect="equal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
    axes[0, 0].set_ylabel("Defects found (%)")
    return save(fig, folder, "roc_curves")


def plot_training_loss(losses, folder):
    """Training loss of FastFlow. losses: category -> list with one value per epoch"""
    fig, axes = plt.subplots(1, len(losses), figsize=(4.4 * len(losses), 3.2), squeeze=False)
    for ax, (category, values) in zip(axes[0], losses.items()):
        ax.plot(range(1, len(values) + 1), values, color=COLORS["fastflow"], linewidth=2)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value / 1000:,.0f}")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set(title=category, xlabel="Epoch")
        ax.grid(axis="y")
    axes[0, 0].set_ylabel("Training loss (in thousands)")
    return save(fig, folder, "fastflow_training_loss")
