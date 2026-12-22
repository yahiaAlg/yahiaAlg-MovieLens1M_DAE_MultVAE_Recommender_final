"""CLI: download and extract MovieLens."""

import argparse
import sys

from recsys.data.download import DATASETS, download_movielens


def main() -> int:
    """Parse arguments and run the download."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), default="ml-1m")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args()
    try:
        folder = download_movielens(args.dataset, args.data_dir, args.force)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Ready: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
