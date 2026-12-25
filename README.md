<div align="center">

# Visual defect detection

Four methods that learn from images of good products only,<br>compared on three product categories of the MVTec AD dataset.

[![Paper: PDF](https://img.shields.io/badge/paper-PDF-1A4273?style=flat-square)](paper/paper.pdf)
[![Dataset: MVTec AD](https://img.shields.io/badge/dataset-MVTec_AD-0A9BDC?style=flat-square)](https://www.mvtec.com/company/research/datasets/mvtec-ad)
[![PyTorch](https://img.shields.io/badge/PyTorch-E8590C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Open in Colab](https://img.shields.io/badge/notebook-open_in_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/asasemahmed/visual-defect-detection/blob/main/notebooks/AI_Quality_Inspection_Experiments.ipynb)
[![MIT License](https://img.shields.io/badge/code-MIT_License-1F883D?style=flat-square)](LICENSE)
[![Anomalib 2.9.1](https://img.shields.io/badge/Anomalib-2.9.1-59636E?style=flat-square)](https://github.com/open-edge-platform/anomalib)

[Results](#results) · [The screw](#why-the-screw-is-hard) · [Methods](#methods) · [Setup](#setup) · [Run it](#run-it) · [Paper](#paper) · [Cite](#cite)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/anomaly-maps-dark.webp">
  <img src="assets/anomaly-maps-light.webp" width="100%" alt="A defective bottle, leather sample and screw, each with the mask of the true defect and the anomaly maps of the classical baseline, PaDiM, PatchCore and FastFlow">
</picture>

<p align="center"><sub>Yellow is a raised anomaly value, red the highest. None of the methods saw a defective image while it was being fitted.</sub></p>

## Results

PatchCore has the highest image AUROC in every category, tied with FastFlow on bottle and leather. Those two categories are close to solved for all three deep learning methods. The screw lies at a different angle in every image, and only PatchCore copes with that.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/image-auroc-dark.svg">
  <img src="assets/image-auroc-light.svg" width="100%" alt="Image AUROC of the four methods on bottle, leather and screw with 95 percent bootstrap intervals. The values are in the table below.">
</picture>

<p align="center"><sub>Image AUROC in %. The dot is the measured value, the band its 95 % bootstrap interval over the test images.</sub></p>

| Method | Bottle | Leather | Screw | Mean image AUROC | Mean pixel AUROC | Time per image |
|:--|--:|--:|--:|--:|--:|--:|
| **PatchCore** | **100.0** | **100.0** | **96.5** | **98.8** | **98.9** | 19.2 ms |
| PaDiM | 99.8 | 99.9 | 76.0 | 91.9 | 98.0 | 8.1 ms |
| FastFlow | **100.0** | **100.0** | 71.1 | 90.4 | 97.2 | 24.0 ms |
| Classical (OpenCV) | 90.1 | 61.5 | 26.2 | 59.3 | 78.9 | 2.0 ms |

The deep learning methods ran on an NVIDIA A100 and the classical baseline on a CPU. For PaDiM and PatchCore, every value that the original papers also report is within 0.6 points of theirs.

## Why the screw is hard

Set the threshold so that no defective screw gets through, and count how many of the 41 good screws are rejected along the way:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screw-false-alarms-dark.svg">
  <img src="assets/screw-false-alarms-light.svg" width="100%" alt="Good screws rejected when no defect is missed: PatchCore 14 of 41, PaDiM 40, FastFlow 38, classical baseline 41">
</picture>

<p align="center"><sub>One block is one good screw, a coloured block is a false alarm. The threshold was set on the test images, so the counts are optimistic.</sub></p>

- **PaDiM** compares each position with the same position in the good images. On a rotated screw that position can show the thread, the head or only background.
- **PatchCore** compares a patch with good patches from any position, so the angle matters much less.
- **FastFlow** reaches 97.8 on the screw in its own paper, with a larger backbone, 448 px images and 500 epochs. Here it had a ResNet-18, 256 px images and 100 epochs, and its loss was still falling at the end.
- **The classical baseline** scores below a random guess, most likely because the good test screws are darker than the training images and it reports the brightness as a defect.

PatchCore leads PaDiM by 20.5 points on the screw (95 % interval 11.9 to 29.8). PaDiM is 4.9 points ahead of FastFlow, but that interval runs from −5.7 to 15.4, so 160 test images are too few to rank the two.

## Methods

| Method | An image is suspicious if … | Backbone | Fitting time |
|:--|:--|:--|--:|
| Classical | it differs from the average good image after blurring, thresholding and opening | none | 6 s |
| [PaDiM](https://arxiv.org/abs/2011.08785) | a feature is far from the Gaussian of the good features at the same position | ResNet-18 | 9 s |
| [PatchCore](https://arxiv.org/abs/2106.08265) | a patch is far from its nearest neighbour in a memory bank of good patches (10 % coreset) | Wide-ResNet-50 | 29 s |
| [FastFlow](https://arxiv.org/abs/2111.07677) | its features have a low likelihood under a trained normalizing flow | ResNet-18 | 607 s |

Fitting time is the mean per category. FastFlow is the only one of the four that is trained with a loss function.

## Setup

| Category | Training images (all good) | Good test images | Defective test images |
|:--|--:|--:|--:|
| Bottle | 209 | 20 | 63 |
| Leather | 245 | 32 | 92 |
| Screw | 320 | 41 | 119 |

All images are resized to 256 × 256 pixels, the random seed is 42, and all four methods go through the same evaluation code. The confidence intervals come from 10,000 bootstrap draws of the test images, with the same draws for every method.

Two limits to keep in mind when reading the numbers: PatchCore uses a larger backbone than PaDiM and FastFlow, so part of its lead may come from there. And only three of the 15 MVTec AD categories were tested, with one run each, so the intervals do not cover the randomness of the training.

## Run it

You need Python 3.11 or newer. A CUDA GPU is used if there is one; without it everything runs on the CPU, and FastFlow then takes very long.

### Install

```bash
git clone https://github.com/asasemahmed/visual-defect-detection.git
cd visual-defect-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

### Download, train, test

```bash
python scripts/download_data.py  # bottle, leather and screw, 0.9 GB
python scripts/train.py          # fits all four methods on all three categories
python scripts/evaluate.py       # writes the result table and the figures
```

On the A100, fitting all twelve models took 33 minutes, and 30 of those were FastFlow. For a first try, take PaDiM on the bottle, which took 11 seconds there:

```bash
python scripts/download_data.py --category bottle
python scripts/train.py --method padim --category bottle
python scripts/evaluate.py --method padim --category bottle
```

### Inspect one image

```bash
python scripts/predict.py --method padim --category bottle --image data/MVTecAD/bottle/test/broken_large/000.png
```

This prints the anomaly score with the decision, good or defective, and saves the heatmap. The threshold comes from `evaluate.py`, so run that first.

### Options

`--method` takes one or more of `classical`, `padim`, `patchcore`, `fastflow`, and `--category` one or more of `bottle`, `leather`, `screw`. Leave them out to use all. The defaults are the settings of the paper.

| Option of `train.py` | Default | |
|:--|:--|:--|
| `--epochs` | 100 | FastFlow only; its paper uses 500 |
| `--coreset` | 0.1 | share of the patch features that PatchCore keeps |
| `--batch-size` | 32 | |
| `--seed` | 42 | |
| `--workers` | 2 | processes that load images |
| `--overwrite` | off | train again even if the model is already saved |

`--data-dir` and `--output-dir` change the folders, and `--help` lists the options of each script.

### What you get

```text
outputs/
├── models/patchcore_screw/     the fitted model, its settings and training time
├── runs/                       scores and example maps of every tested model
├── results.csv                 all metrics with the 95 % intervals
├── figures/                    AUROC bars, ROC curves, heatmaps, FastFlow loss
└── predictions/                heatmaps from predict.py
```

The numbers in this README come from the [notebook](notebooks/AI_Quality_Inspection_Experiments.ipynb), which is saved with its outputs, and are also in [`results/results.csv`](results/results.csv). The scripts contain the same methods and the same evaluation, split into modules. On other hardware the values can differ slightly.

## Code

```text
defect_detection/
├── config.py          categories, methods and default settings
├── data.py            download, images and masks
├── classical.py       method 1: OpenCV baseline
├── deep.py            methods 2 to 4: PaDiM, PatchCore and FastFlow with Anomalib
├── evaluation.py      metrics, test loop, bootstrap intervals
├── plots.py           heatmaps and charts
├── store.py           saves and loads the fitted models
└── cli.py             options that the scripts share
scripts/               download_data.py, train.py, evaluate.py, predict.py
tests/                 fast tests that need neither the dataset nor a GPU
notebooks/             the original Colab notebook with all outputs
results/               result table of the A100 run
paper/                 the paper as PDF
LICENSE                MIT License for the code
```

Every detector has the same four methods: `fit`, `predict`, `save` and `load`. `predict` takes an RGB image and returns the anomaly map and the anomaly score, so a new method can be tested with the same evaluation as soon as it does that.

```bash
pip install -e ".[dev]"
python -m pytest
```

## Paper

<a href="paper/paper.pdf"><img src="assets/paper-page-1.jpg" width="210" align="right" alt="First page of the paper"></a>

**Unsupervised Anomaly Detection for Visual Quality Inspection: A Comparison of Four Methods on MVTec AD**<br>
Asem Marwad, Technische Hochschule Deggendorf, 2026

[Read the PDF](paper/paper.pdf) (4 pages). It has the equations, the pixel-level results for each category, the ROC curves on the screw and the full comparison with the published values.

This is a course paper from the Machine Vision module in the winter semester 2026/27. It has not been peer reviewed.

<br clear="right">

## Cite

```bibtex
@misc{marwad2026defects,
  author       = {Asem Marwad},
  title        = {Unsupervised Anomaly Detection for Visual Quality Inspection:
                  A Comparison of Four Methods on {MVTec AD}},
  year         = {2026},
  howpublished = {\url{https://github.com/asasemahmed/visual-defect-detection}},
  note         = {Course paper, Technische Hochschule Deggendorf}
}
```

## Data and licence

The code is under the [MIT License](LICENSE), so you can use, change and share it, also commercially, as long as you keep the copyright notice. The licence covers the code only. The paper and the images are not part of it.

The product images in the figures, the paper and the notebook are from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) by Bergmann et al. (CVPR 2019). The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which excludes commercial use, and the figures made from it are shared under the same licence. The dataset itself is not in this repository.

PaDiM, PatchCore and FastFlow were run with [Anomalib](https://github.com/open-edge-platform/anomalib).
