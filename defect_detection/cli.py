"""Command line options that the scripts share."""
import argparse

from .config import CATEGORIES, METHODS


def parser(description):
    """Options for the folders. RawDescription keeps the examples in the help text readable."""
    options = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--data-dir", default="data/MVTecAD", help="folder of the dataset (default: %(default)s)")
    options.add_argument("--output-dir", default="outputs", help="folder for models and results (default: %(default)s)")
    return options


def add_selection(options):
    """--method and --category, each with one or more names. The default is all of them."""
    options.add_argument("--method", nargs="+", choices=METHODS, default=list(METHODS), metavar="NAME",
                         help=f"one or more of: {', '.join(METHODS)} (default: all)")
    options.add_argument("--category", nargs="+", choices=CATEGORIES, default=list(CATEGORIES), metavar="NAME",
                         help=f"one or more of: {', '.join(CATEGORIES)} (default: all)")
