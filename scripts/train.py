"""Fit or train the methods on the good training images and save the models.

    python scripts/train.py                                        all methods, all categories
    python scripts/train.py --method patchcore --category screw    one model
    python scripts/train.py --method fastflow --epochs 500         longer FastFlow training

A model that is already saved is skipped. Use --overwrite to train it again.
"""
import time

from defect_detection.cli import add_selection, parser
from defect_detection.config import METHODS, Settings
from defect_detection.store import create_detector, is_saved, model_folder, save_detector


def main():
    default = Settings()
    options = parser(__doc__)
    add_selection(options)
    options.add_argument("--epochs", type=int, default=default.fastflow_epochs, help="FastFlow epochs (default: %(default)s)")
    options.add_argument("--batch-size", type=int, default=default.batch_size, help="default: %(default)s")
    options.add_argument("--coreset", type=float, default=default.patchcore_coreset,
                         help="share of the patch features that PatchCore keeps (default: %(default)s)")
    options.add_argument("--workers", type=int, default=default.num_workers, help="processes that load images (default: %(default)s)")
    options.add_argument("--seed", type=int, default=default.seed, help="random seed (default: %(default)s)")
    options.add_argument("--overwrite", action="store_true", help="train again if the model is already saved")
    args = options.parse_args()
    settings = Settings(batch_size=args.batch_size, num_workers=args.workers, seed=args.seed,
                        patchcore_coreset=args.coreset, fastflow_epochs=args.epochs)

    for method in args.method:
        for category in args.category:
            if is_saved(args.output_dir, method, category) and not args.overwrite:
                print(f"{METHODS[method]} on {category}: already saved, skipped")
                continue
            print(f"{METHODS[method]} on {category} ...")
            start = time.perf_counter()
            detector = create_detector(method, settings).fit(args.data_dir, category)
            seconds = time.perf_counter() - start
            save_detector(detector, args.output_dir, method, category, settings, seconds)
            print(f"    done in {seconds:.0f} s, saved in {model_folder(args.output_dir, method, category)}")


if __name__ == "__main__":
    main()
