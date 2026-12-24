"""Inspect one image: print the anomaly score and the decision, and save the heatmap.

    python scripts/predict.py --method patchcore --category screw --image my_screw.png

The decision uses the threshold that evaluate.py found for this model, so run evaluate.py first.
"""
from pathlib import Path

import numpy as np

from defect_detection.cli import parser
from defect_detection.config import CATEGORIES, METHODS
from defect_detection.data import load_image, resize
from defect_detection.evaluation import load_run
from defect_detection.plots import draw_heatmap, plt, save
from defect_detection.store import load_detector


def main():
    options = parser(__doc__)
    options.add_argument("--method", choices=METHODS, default="patchcore", help="default: %(default)s")
    options.add_argument("--category", choices=CATEGORIES, required=True)
    options.add_argument("--image", required=True, help="image file of the product")
    args = options.parse_args()

    image = load_image(args.image)
    detector, _ = load_detector(args.output_dir, args.method, args.category)
    anomaly_map, score = detector.predict(image)
    run = load_run(args.output_dir, args.method, args.category)
    if run:
        decision = "defective" if score >= run["threshold"] else "good"
        print(f"Score {score:.4g}, threshold {run['threshold']:.4g}: {decision}")
        map_range = run["map_range"]
    else:
        decision = "not tested yet"
        print(f"Score {score:.4g}. There is no threshold yet: run scripts/evaluate.py for this model first.")
        map_range = np.percentile(anomaly_map, [90, 99.9])

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8), layout="constrained")
    pictures = [resize(image), draw_heatmap(resize(image), anomaly_map, map_range)]
    for ax, picture, title in zip(axes, pictures, ["Image", f"{METHODS[args.method]}: {decision}"]):
        ax.imshow(picture)
        ax.set_title(title)
        ax.axis("off")
    name = f"{Path(args.image).stem}_{args.method}_{args.category}"
    print("Heatmap:", save(fig, Path(args.output_dir) / "predictions", name))


if __name__ == "__main__":
    main()
