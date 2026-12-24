"""Test the saved models on the test images, then write the result table and the figures.

    python scripts/evaluate.py                                        all methods, all categories
    python scripts/evaluate.py --method patchcore --category screw    one model

The table and the figures contain every model that was tested so far.
"""
import json
from pathlib import Path

from defect_detection import plots
from defect_detection.cli import add_selection, parser
from defect_detection.config import CATEGORIES, METHODS
from defect_detection.evaluation import add_confidence_intervals, load_runs, results_table, run_test, save_run
from defect_detection.store import load_detector, model_folder


def main():
    options = parser(__doc__)
    add_selection(options)
    args = options.parse_args()

    for method in args.method:
        for category in args.category:
            detector, info = load_detector(args.output_dir, method, category)
            metrics, arrays = run_test(detector, args.data_dir, category)
            metrics = {**{name: info[name] for name in ("method", "category", "backbone", "fit_seconds")}, **metrics}
            save_run(args.output_dir, metrics, arrays)
            print(f"{METHODS[method]:9} {category:8} image AUROC {metrics['image_auroc']:5.1f}   "
                  f"pixel AUROC {metrics['pixel_auroc']:5.1f}   {metrics['ms_per_image']:6.1f} ms per image")

    print("Computing the confidence intervals and drawing the figures ...")
    runs = add_confidence_intervals(load_runs(args.output_dir))
    table_file = Path(args.output_dir) / "results.csv"
    results_table(runs).round(4).to_csv(table_file, index=False)

    figures = Path(args.output_dir) / "figures"
    plots.plot_auroc(runs, "image_auroc", "Image AUROC: is the product defective?", figures)
    plots.plot_auroc(runs, "pixel_auroc", "Pixel AUROC: is the defect in the right place?", figures)
    plots.plot_roc(runs, figures)
    for category in CATEGORIES:
        group = [run for run in runs if run["category"] == category]
        if group:
            plots.plot_heatmaps(group, category, args.data_dir, figures)
    losses = {}
    for run in runs:
        if run["method"] == "fastflow":
            info = model_folder(args.output_dir, "fastflow", run["category"]) / "info.json"
            losses[run["category"]] = json.loads(info.read_text())["losses"]
    if losses:
        plots.plot_training_loss(losses, figures)
    print(f"Table: {table_file}\nFigures: {figures}")


if __name__ == "__main__":
    main()
