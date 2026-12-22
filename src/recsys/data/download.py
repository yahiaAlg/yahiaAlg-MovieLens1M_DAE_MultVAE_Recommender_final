"""Download, verify and extract MovieLens archives."""

import urllib.request
import zipfile
from pathlib import Path

DATASETS = {
    "ml-1m": ("https://files.grouplens.org/datasets/movielens/ml-1m.zip", "ml-1m"),
    "ml-10m": ("https://files.grouplens.org/datasets/movielens/ml-10m.zip", "ml-10M100K"),
}


def is_valid_zip(path: Path) -> bool:
    """Return True if `path` is a readable, uncorrupted zip archive."""
    if not path.is_file() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return archive.testzip() is None


def safe_extract(archive_path: Path, destination: Path) -> None:
    """Extract an archive, rejecting members that would escape `destination`."""
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"Unsafe path in archive: {member}")
        archive.extractall(root)


def download_movielens(dataset_name: str, data_dir: str, force: bool = False) -> str:
    """Download (if needed) and extract a MovieLens archive; return the folder path."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset_name!r}; choose from {list(DATASETS)}")
    url, folder = DATASETS[dataset_name]
    destination = Path(data_dir)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"{dataset_name}.zip"

    if force or not is_valid_zip(archive):
        partial = archive.with_suffix(".part")
        print(f"Downloading {url}")
        try:
            urllib.request.urlretrieve(url, partial)
        except OSError as error:
            partial.unlink(missing_ok=True)
            raise RuntimeError(
                f"Download failed ({error}). Download {url} yourself and save it as {archive}."
            ) from error
        if not is_valid_zip(partial):
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file from {url} is not a valid zip archive")
        partial.replace(archive)
    else:
        print(f"Using existing archive {archive}")

    safe_extract(archive, destination)
    return str(destination / folder)
