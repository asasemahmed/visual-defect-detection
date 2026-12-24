"""Methods 2 to 4: PaDiM, PatchCore and FastFlow with Anomalib.

All three use a CNN that was pre-trained on ImageNet and stays frozen. PaDiM and PatchCore need one pass over the
good images. FastFlow is the only one that is trained with a loss function.
"""
import logging
import tempfile
from pathlib import Path

import torch
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Fastflow, Padim, Patchcore
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import Callback

from .config import IMAGE_SIZE
from .data import list_images

for name in list(logging.root.manager.loggerDict):  # hide the long log messages of Anomalib and Lightning
    if name.startswith(("anomalib", "lightning", "pytorch_lightning")):
        logging.getLogger(name).setLevel(logging.ERROR)

MODELS = {"padim": Padim, "patchcore": Patchcore, "fastflow": Fastflow}


class LossHistory(Callback):
    """Remember the mean training loss of every epoch."""

    def __init__(self):
        self.losses = []

    def on_train_epoch_end(self, trainer, model):
        if "train_loss_epoch" in trainer.callback_metrics:
            self.losses.append(float(trainer.callback_metrics["train_loss_epoch"]))
            if len(self.losses) % 10 == 0:
                print(f"    epoch {len(self.losses):3d}   loss {self.losses[-1]:12,.0f}")


class DeepDetector:
    FILE = "model.pt"

    def __init__(self, method, settings):
        self.method, self.settings = method, settings
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.losses = []

    def build(self):
        """Create the Anomalib model. The input is resized to 256 x 256 and normalized like ImageNet.

        The post-processing, metrics and image export of Anomalib are switched off,
        because all four methods are tested with the same code (evaluation.py).
        """
        model_class = MODELS[self.method]
        options = {"coreset_sampling_ratio": self.settings.patchcore_coreset} if self.method == "patchcore" else {}
        return model_class(
            backbone=self.settings.backbone(self.method),
            pre_processor=model_class.configure_pre_processor((IMAGE_SIZE, IMAGE_SIZE)),
            post_processor=False, evaluator=False, visualizer=False, **options,
        )

    def fit(self, data_dir, category):
        """Fit (PaDiM, PatchCore) or train (FastFlow) the model on the good training images."""
        list_images(data_dir, category)  # stops here if the images are missing: Anomalib would download all of MVTec AD
        seed_everything(self.settings.seed, workers=True)
        data = MVTecAD(root=data_dir, category=category, train_batch_size=self.settings.batch_size,
                       num_workers=self.settings.num_workers)
        model, history = self.build(), LossHistory()
        with tempfile.TemporaryDirectory() as folder:  # Anomalib writes its own checkpoints; we save the model in save()
            engine = Engine(
                callbacks=[history],
                max_epochs=self.settings.fastflow_epochs if self.method == "fastflow" else 1,
                limit_val_batches=0,  # no validation: the test images are used only for the final test
                accelerator="gpu" if self.device == "cuda" else "cpu", devices=1,
                default_root_dir=folder, enable_progress_bar=False, enable_model_summary=False,
            )
            engine.fit(model=model, datamodule=data)
        self.model, self.losses = model.to(self.device).eval(), history.losses
        return self

    @torch.no_grad()
    def predict(self, image):
        """Return the anomaly map and the anomaly score of one RGB image."""
        x = torch.from_numpy(image).permute(2, 0, 1).float().div(255).unsqueeze(0)  # shape (1, 3, H, W), values 0..1
        output = self.model.model(self.model.pre_processor.transform(x.to(self.device)))
        return output.anomaly_map.squeeze().float().cpu().numpy(), float(output.pred_score)

    def save(self, folder):
        torch.save(self.model.state_dict(), Path(folder) / self.FILE)

    def load(self, folder):
        model = self.build()
        model.load_state_dict(torch.load(Path(folder) / self.FILE, map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()
        return self
