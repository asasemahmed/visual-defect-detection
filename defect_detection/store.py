"""Create, save and load the detectors. Every model gets its own folder, for example outputs/models/patchcore_screw."""
import json
from dataclasses import asdict
from pathlib import Path

from .classical import ClassicalDetector
from .config import Settings


def create_detector(method, settings):
    if method == "classical":
        return ClassicalDetector()
    from .deep import DeepDetector  # imported only when needed, because Anomalib takes some seconds to load

    return DeepDetector(method, settings)


def model_folder(output_dir, method, category):
    return Path(output_dir) / "models" / f"{method}_{category}"


def is_saved(output_dir, method, category):
    return (model_folder(output_dir, method, category) / "info.json").exists()


def save_detector(detector, output_dir, method, category, settings, fit_seconds):
    folder = model_folder(output_dir, method, category)
    folder.mkdir(parents=True, exist_ok=True)
    detector.save(folder)
    info = {"method": method, "category": category, "backbone": settings.backbone(method), "fit_seconds": fit_seconds,
            "settings": asdict(settings), "losses": list(detector.losses)}
    (folder / "info.json").write_text(json.dumps(info, indent=2))  # written last: it marks a finished model


def load_detector(output_dir, method, category):
    """Return the detector and the information that was saved with it."""
    folder = model_folder(output_dir, method, category)
    if not is_saved(output_dir, method, category):
        raise FileNotFoundError(f"No model in {folder}. "
                                f"Run this first: python scripts/train.py --method {method} --category {category}")
    info = json.loads((folder / "info.json").read_text())
    return create_detector(method, Settings(**info["settings"])).load(folder), info
