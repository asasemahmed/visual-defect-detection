"""Test the detectors. All four methods go through the same code."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

from .config import CATEGORIES, METHODS
from .data import example_keys, list_images, load_image, load_mask

COLUMNS = ["method", "category", "backbone", "image_auroc", "ci_low", "ci_high", "pixel_auroc", "f1", "false_alarms",
           "missed_defects", "false_alarms_without_miss", "ms_per_image", "fit_seconds"]


def compute_metrics(labels, scores, masks, maps):
    """Metrics of one method on one category.

    labels: 0 = good, 1 = defective (one value per image)    scores: anomaly score per image
    masks:  true defects, shape (N, H, W)                     maps:   anomaly maps, shape (N, H, W)
    """
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    best = f1[:-1].argmax()  # the threshold with the best F1 score
    predicted = scores >= thresholds[best]
    return {
        "image_auroc": 100 * roc_auc_score(labels, scores),
        "pixel_auroc": 100 * roc_auc_score(masks.ravel(), maps.ravel()),
        "f1": 100 * float(f1[best]),
        "threshold": float(thresholds[best]),
        "false_alarms": int((predicted & (labels == 0)).sum()),      # good products marked as defective
        "missed_defects": int((~predicted & (labels == 1)).sum()),   # defective products marked as good
        # false alarms if the threshold is so low that no defective product is missed
        "false_alarms_without_miss": int((scores[labels == 0] >= scores[labels == 1].min()).sum()),
    }


def run_test(detector, data_dir, category):
    """Run a detector on all test images of one category. Returns the metrics and the arrays for the figures."""
    _, test = list_images(data_dir, category)
    maps, scores, seconds = [], [], []
    for path in test.path:
        image = load_image(path)
        start = time.perf_counter()
        anomaly_map, score = detector.predict(image)
        seconds.append(time.perf_counter() - start)
        maps.append(anomaly_map)
        scores.append(score)
    maps, scores, labels = np.stack(maps), np.array(scores), test.label.to_numpy()
    masks = np.stack([load_mask(data_dir, category, key) for key in test.key])

    metrics = compute_metrics(labels, scores, masks, maps)
    metrics["ms_per_image"] = 1000 * float(np.median(seconds))  # median, because the first image is slower
    keys, order = example_keys(test), list(test.key)
    arrays = {"labels": labels, "scores": scores, "example_keys": np.array(keys),
              "example_maps": np.stack([maps[order.index(key)] for key in keys]),
              "map_range": np.percentile(maps, [90, 99.9])}  # colour range of the heatmaps
    return metrics, arrays


def save_run(output_dir, metrics, arrays):
    folder = Path(output_dir) / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{metrics['method']}_{metrics['category']}"
    np.savez_compressed(folder / f"{name}.npz", **arrays)
    (folder / f"{name}.json").write_text(json.dumps(metrics, indent=2))


def load_run(output_dir, method, category):
    """Return the metrics and arrays of one tested model, or None if it was not tested yet."""
    file = Path(output_dir) / "runs" / f"{method}_{category}.json"
    if not file.exists():
        return None
    with np.load(file.with_suffix(".npz")) as arrays:
        return {**json.loads(file.read_text()), **{name: arrays[name] for name in arrays.files}}


def load_runs(output_dir):
    """All tested models, in the order of the paper."""
    runs = [load_run(output_dir, method, category) for method in METHODS for category in CATEGORIES]
    return [run for run in runs if run is not None]


def add_confidence_intervals(runs, draws=10_000, seed=42):
    """Add the 95 % bootstrap interval of the image AUROC to every run.

    The test images are drawn again with replacement. Within a category, all methods get the same draws.
    """
    rng = np.random.default_rng(seed)
    for category in CATEGORIES:
        group = [run for run in runs if run["category"] == category]
        if not group:
            continue
        labels = group[0]["labels"]
        good, defective = np.where(labels == 0)[0], np.where(labels == 1)[0]
        drawn = [(rng.choice(defective, len(defective)), rng.choice(good, len(good))) for _ in range(draws)]
        for run in group:
            scores = run["scores"].astype(float)
            # 1 if the first image has the higher score, 0.5 if both are equal: the mean over all pairs is the AUROC
            wins = 100 * ((scores[:, None] > scores[None, :]) + 0.5 * (scores[:, None] == scores[None, :]))
            values = [wins[np.ix_(d, g)].mean() for d, g in drawn]
            run["ci_low"], run["ci_high"] = np.percentile(values, [2.5, 97.5])
    return runs


def results_table(runs):
    """One row per method and category."""
    table = pd.DataFrame(runs)[COLUMNS]
    table["method"] = table["method"].map(METHODS)
    return table
