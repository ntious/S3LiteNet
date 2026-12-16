"""Leakage guards on the processed splits (skipped until `s3litenet prepare` has been run)."""
import numpy as np
import pandas as pd
import pytest

from s3litenet.data import config, normalise_columns
from s3litenet.utils import DATA_DIR, DATASETS, read_json


def test_normalise_columns_collisions():
    df = pd.DataFrame(columns=[" Flow Bytes/s", "flow_bytes_s", "Fwd Header Length.1"])
    assert list(normalise_columns(df).columns) == ["flow_bytes_s", "flow_bytes_s__2", "fwd_header_length_1"]


@pytest.mark.parametrize("name", DATASETS)
def test_processed_split(name):
    d = DATA_DIR / "processed" / name
    if not (d / "manifest.json").exists():
        pytest.skip("dataset not prepared")
    m = read_json(d / "manifest.json")
    feats = m["selected_features"]
    assert len(feats) == 12
    spec = config()["datasets"][name]
    removed = set(spec.get("drop", [])) | {spec["label"]}
    kept = set(m["cleaning"]["columns_after_cleaning"])
    assert not removed & kept  # label, label-adjacent and identifier columns never reach the features
    assert set(m["cleaning"]["dropped_identifier_or_label_adjacent"]) == set(spec.get("drop", []))
    parts = {p: pd.read_parquet(d / f"{p}.parquet") for p in ("train", "val", "test")}
    for df in parts.values():
        assert list(df.columns) == [*feats, "label"]
        assert set(np.unique(df["label"])) == {0, 1}
    n = sum(len(df) for df in parts.values())
    assert n == m["cleaning"]["rows_after_cleaning"]
    assert abs(len(parts["train"]) / n - 0.70) < 0.001 and abs(len(parts["test"]) / n - 0.20) < 0.001
    tr = parts["train"][feats]
    assert tr.min().min() >= -1e-6 and tr.max().max() <= 1 + 1e-6  # min-max fitted on train
