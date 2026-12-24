"""Names and settings of the experiments. The defaults are the settings of the paper."""
from dataclasses import dataclass

CATEGORIES = ("bottle", "leather", "screw")
METHODS = {"classical": "Classical", "padim": "PaDiM", "patchcore": "PatchCore", "fastflow": "FastFlow"}
IMAGE_SIZE = 256  # every method works on 256 x 256 images


@dataclass(frozen=True)
class Settings:
    """Everything that can be changed for a training run."""

    batch_size: int = 32
    num_workers: int = 2
    seed: int = 42
    padim_backbone: str = "resnet18"
    patchcore_backbone: str = "wide_resnet50_2"
    patchcore_coreset: float = 0.10  # share of the patch features that stay in the memory bank
    fastflow_backbone: str = "resnet18"
    fastflow_epochs: int = 100  # the FastFlow paper trains for 500 epochs

    def backbone(self, method):
        return "none" if method == "classical" else getattr(self, f"{method}_backbone")
