"""Fast tests without Anomalib and without the dataset: python -m pytest"""
import cv2
import numpy as np
import pytest

from defect_detection.classical import ClassicalDetector
from defect_detection.data import list_images
from defect_detection.evaluation import add_confidence_intervals, compute_metrics, load_run, run_test, save_run


@pytest.fixture
def data_dir(tmp_path):
    """A tiny dataset in the folder structure of MVTec AD: grey plates, the defective ones have a white spot."""
    rng = np.random.default_rng(0)

    def write(path, spot=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        image = rng.integers(95, 105, (300, 300, 3), dtype=np.uint8)
        if spot:
            cv2.circle(image, (200, 100), 25, (255, 255, 255), -1)
        cv2.imwrite(str(path), image)

    root = tmp_path / "bottle"
    for i in range(6):
        write(root / "train" / "good" / f"{i:03}.png")
    for i in range(4):
        write(root / "test" / "good" / f"{i:03}.png")
        write(root / "test" / "spot" / f"{i:03}.png", spot=True)
        mask = cv2.circle(np.zeros((300, 300), np.uint8), (200, 100), 25, 255, -1)
        (root / "ground_truth" / "spot").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "ground_truth" / "spot" / f"{i:03}_mask.png"), mask)
    return tmp_path


def test_classical_detector_finds_the_spot(data_dir, tmp_path):
    detector = ClassicalDetector().fit(data_dir, "bottle")
    metrics, arrays = run_test(detector, data_dir, "bottle")
    assert metrics["image_auroc"] == 100
    assert metrics["pixel_auroc"] > 95
    assert (metrics["false_alarms"], metrics["missed_defects"], metrics["false_alarms_without_miss"]) == (0, 0, 0)

    detector.save(tmp_path)
    metrics_loaded, arrays_loaded = run_test(ClassicalDetector().load(tmp_path), data_dir, "bottle")
    assert np.array_equal(arrays["scores"], arrays_loaded["scores"])


def test_metrics_count_the_mistakes():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([1.0, 2.0, 5.0, 4.0, 6.0, 7.0])  # one good image has a higher score than a defective one
    maps = np.arange(24, dtype=float).reshape(6, 2, 2)
    metrics = compute_metrics(labels, scores, maps > 15, maps)
    assert metrics["image_auroc"] == pytest.approx(100 * 8 / 9)
    assert metrics["pixel_auroc"] == 100
    assert (metrics["false_alarms"], metrics["missed_defects"]) == (1, 0)
    assert metrics["false_alarms_without_miss"] == 1


def test_confidence_interval_contains_the_auroc(tmp_path):
    rng = np.random.default_rng(1)
    labels = np.repeat([0, 1], 40)
    run = {"method": "padim", "category": "screw", "labels": labels, "scores": rng.normal(labels, 1)}
    add_confidence_intervals([run], draws=500)
    auroc = compute_metrics(labels, run["scores"], labels[:, None, None], run["scores"][:, None, None])["image_auroc"]
    assert run["ci_low"] < auroc < run["ci_high"]


def test_runs_are_saved_and_loaded(tmp_path):
    save_run(tmp_path, {"method": "padim", "category": "screw", "threshold": 1.5}, {"scores": np.array([1.0, 2.0])})
    run = load_run(tmp_path, "padim", "screw")
    assert run["threshold"] == 1.5 and run["scores"].tolist() == [1.0, 2.0]
    assert load_run(tmp_path, "padim", "bottle") is None


def test_missing_data_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        list_images(tmp_path, "bottle")
