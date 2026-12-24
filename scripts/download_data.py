"""Download the three MVTec AD categories of this project (about 0.9 GB).

    python scripts/download_data.py
    python scripts/download_data.py --category bottle

The dataset is licensed under CC BY-NC-SA 4.0: no commercial use.
"""
from defect_detection.cli import add_selection, parser
from defect_detection.data import download, list_images


def main():
    options = parser(__doc__)
    add_selection(options)
    args = options.parse_args()

    download(args.data_dir, args.category)
    for category in args.category:
        train, test = list_images(args.data_dir, category)
        print(f"{category:8} {len(train)} training images, {(test.label == 0).sum()} good and "
              f"{(test.label == 1).sum()} defective test images")


if __name__ == "__main__":
    main()
