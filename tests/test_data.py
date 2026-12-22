"""Tests for download, parsing, preprocessing and splitting."""

import zipfile

import pandas as pd
import pytest

from recsys.data.dataset import prepare_dataset
from recsys.data.download import download_movielens, safe_extract
from recsys.data.movielens import read_ratings
from recsys.data.preprocessing import build_implicit_feedback, filter_min_interactions
from recsys.data.splitting import leave_one_out_split


def frame(rows):
    """Build a ratings table from tuples."""
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])


def test_parser_reads_values_and_rejects_bad_rows(tmp_path):
    path = tmp_path / "ratings.dat"
    path.write_text("1::10::4.5::100\n2::11::3::101\n")
    assert read_ratings(path)["rating"].tolist() == [4.5, 3.0]
    path.write_text("1::10::4::100\n2::11::3\n")
    with pytest.raises(ValueError):
        read_ratings(path)


def test_threshold_includes_equal():
    ratings = frame([(1, 1, 3.5, 1), (1, 2, 4.0, 2), (1, 3, 5.0, 3)])
    assert build_implicit_feedback(ratings, 4.0)["item_id"].tolist() == [2, 3]


def test_k_core_is_iterative():
    # Removing rare item 9 leaves user 3 with one event, so user 3 must go too.
    pairs = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 9)]
    data = pd.DataFrame(pairs, columns=["user_id", "item_id"])
    result, report = filter_min_interactions(data, 2, 2)
    assert sorted(result["user_id"].unique()) == [1, 2]
    assert report["removed_by_item_filter"] == 1
    assert report["removed_by_user_filter"] == 1


def test_split_is_chronological_and_disjoint():
    data = pd.DataFrame(
        {"user_id": [1] * 4 + [2] * 2, "item_id": [7, 5, 6, 8, 1, 2],
         "timestamp": [30, 10, 20, 30, 1, 2], "value": 1}
    )
    train, validation, test, excluded = leave_one_out_split(data)
    assert train["item_id"].tolist() == [5, 6]
    assert validation["item_id"].tolist() == [7]  # tie at t=30 broken by item ID
    assert test["item_id"].tolist() == [8]
    assert excluded == 1


def test_pipeline_has_no_overlap_and_reversible_ids(config, data):
    assert data.train.multiply(data.validation).nnz == 0
    assert data.train.multiply(data.test).nnz == 0
    assert data.validation.multiply(data.test).nnz == 0
    assert len(set(data.item_ids.tolist())) == data.train.shape[1]
    with pytest.raises(FileExistsError):
        prepare_dataset(config)


def test_existing_archive_is_reused(tmp_path):
    with zipfile.ZipFile(tmp_path / "ml-1m.zip", "w") as archive:
        archive.writestr("ml-1m/ratings.dat", "1::1::5::1\n")
    folder = download_movielens("ml-1m", str(tmp_path))
    assert (tmp_path / "ml-1m" / "ratings.dat").is_file() and folder.endswith("ml-1m")


def test_unsafe_archive_is_rejected(tmp_path):
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr("../escape.txt", "x")
    with pytest.raises(ValueError):
        safe_extract(tmp_path / "bad.zip", tmp_path / "out")
