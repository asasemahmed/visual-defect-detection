"""Download MVTec AD and read its images and masks."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import CATEGORIES, IMAGE_SIZE

# A copy of MVTec AD on Hugging Face with the original folders, fixed to one revision.
REPOSITORY, REVISION = "foersben/mvtec-ad", "c75b39616f84db43677bcc8228caaafaf5096d7f"


def download(data_dir, categories=CATEGORIES):
    """Download only the chosen categories. Files that are already there are not downloaded again."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=REPOSITORY, repo_type="dataset", revision=REVISION, local_dir=data_dir,
                      allow_patterns=[f"{category}/*" for category in categories])


def list_images(data_dir, category):
    """Return the paths of the good training images and a table of all test images."""
    root = Path(data_dir) / category
    train = sorted((root / "train" / "good").glob("*.png"))
    test = pd.DataFrame([
        {"key": f"{path.parent.name}/{path.stem}", "path": path, "defect": path.parent.name,
         "label": int(path.parent.name != "good")}
        for path in sorted((root / "test").glob("*/*.png"))
    ])
    if not train or test.empty:
        raise FileNotFoundError(f"No images in {root}. Run this first: python scripts/download_data.py")
    return train, test


def load_image(path):
    """Read an image file as an RGB array."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read the image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize(image):
    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def load_mask(data_dir, category, key):
    """Mask of the true defect as a True/False array. Good images have an empty mask."""
    defect, number = key.split("/")
    if defect == "good":
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    path = Path(data_dir) / category / "ground_truth" / defect / f"{number}_mask.png"
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read the mask {path}")
    return cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST) > 0


def example_keys(test):
    """The test images shown in the figures: one of each of the first three defect types and one good image."""
    defects = [defect for defect in test.defect.unique() if defect != "good"][:3]
    return [test[test.defect == defect].key.iloc[0] for defect in defects + ["good"]]
