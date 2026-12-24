<div align="center">

# Visual defect detection

Four methods that learn from images of good products only,<br>compared on three product categories of the MVTec AD dataset.

[![Paper: PDF](https://img.shields.io/badge/paper-PDF-1A4273?style=flat-square)](paper/paper.pdf)
[![Dataset: MVTec AD](https://img.shields.io/badge/dataset-MVTec_AD-0A9BDC?style=flat-square)](https://www.mvtec.com/company/research/datasets/mvtec-ad)
[![PyTorch](https://img.shields.io/badge/PyTorch-E8590C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Anomalib 2.9.1](https://img.shields.io/badge/Anomalib-2.9.1-59636E?style=flat-square)](https://github.com/open-edge-platform/anomalib)

[Results](#results) · [The screw](#why-the-screw-is-hard) · [Methods](#methods) · [Setup](#setup) · [Paper](#paper) · [Cite](#cite)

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

## Paper

<a href="paper/paper.pdf"><img src="assets/paper-page-1.jpg" width="210" align="right" alt="First page of the paper"></a>

**Unsupervised Anomaly Detection for Visual Quality Inspection: A Comparison of Four Methods on MVTec AD**<br>
Asem Marwad, Technische Hochschule Deggendorf, 2026

[Read the PDF](paper/paper.pdf) (4 pages). It has the equations, the pixel-level results for each category, the ROC curves on the screw and the full comparison with the published values.

This is a course paper from the Machine Vision module in the winter semester 2026/27. It has not been peer reviewed.

The code of the experiments is not in this repository yet.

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

The product images in the figures and in the paper are from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) by Bergmann et al. (CVPR 2019). The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which excludes commercial use, and the figures made from it are shared under the same licence. The dataset itself is not in this repository.

PaDiM, PatchCore and FastFlow were run with [Anomalib](https://github.com/open-edge-platform/anomalib).
