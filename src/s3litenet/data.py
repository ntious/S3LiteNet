"""Dataset download, cleaning, de-duplication, splitting, train-only transformation and feature selection.

Implements paper Section 4.1. Every fitted step (imputation, one-hot vocabulary, min-max scaling,
random-forest SHAP ranking) uses the training partition only. Outputs per dataset:

    data/processed/<dataset>/{train,val,test}.parquet   12 selected features + "label" (float32 / int8)
    data/processed/<dataset>/manifest.json              sources, counts, dropped columns, selected
                                                        features with SHAP importances, file hashes
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import CONFIGS, DATA_DIR, load_yaml, sha256_file, write_json

LOG = logging.getLogger(__name__)
TARGET = "label"
BENIGN_TOKENS = {"benign", "normal", "background", "0", "false", "no"}


# ----------------------------------------------------------------------------- download / load
def config() -> dict:
    return load_yaml(CONFIGS / "datasets.yaml")


def download(name: str, raw_dir: Path | None = None) -> list[Path]:
    """Download the pinned raw files of one dataset (cached by huggingface_hub)."""
    from huggingface_hub import hf_hub_download

    spec = config()["datasets"][name]
    raw_dir = raw_dir or DATA_DIR / "raw" / name
    paths = []
    for fname in spec["files"]:
        p = hf_hub_download(spec["repo"], fname, repo_type="dataset", revision=spec["revision"],
                            local_dir=raw_dir)
        paths.append(Path(p))
    return paths


def load_raw(name: str) -> pd.DataFrame:
    """Concatenate the raw files in the order listed in configs/datasets.yaml."""
    frames = []
    for p in download(name):
        frames.append(pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, low_memory=False))
    return pd.concat(frames, axis=0, ignore_index=True)


# ----------------------------------------------------------------------------- cleaning
def normalise_column(col: object) -> str:
    s = str(col).strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[\-/\\.:;,|]+", "_", s)
    s = re.sub(r"[()\[\]{}]", "", s)
    return re.sub(r"_+", "_", s).strip("_")


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise names; collisions get deterministic suffixes (col, col__2, ...)."""
    seen: dict[str, int] = {}
    out = []
    for c in map(normalise_column, df.columns):
        seen[c] = seen.get(c, 0) + 1
        out.append(c if seen[c] == 1 else f"{c}__{seen[c]}")
    df = df.copy()
    df.columns = out
    return df


def binary_label(y: pd.Series) -> pd.Series:
    """0 = benign/normal, 1 = attack/anomaly."""
    if pd.api.types.is_bool_dtype(y):
        return y.astype(int)
    if pd.api.types.is_numeric_dtype(y):
        return (y != 0).astype(int)
    return (~y.astype(str).str.strip().str.lower().isin(BENIGN_TOKENS)).astype(int)


def clean(name: str, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    cfg, spec = config(), config()["datasets"][name]
    report: dict = {"rows_raw": int(len(raw)), "cols_raw": int(raw.shape[1])}

    df = normalise_columns(raw)
    label_col = normalise_column(spec["label"])
    if label_col not in df.columns:
        raise KeyError(f"{name}: label column '{label_col}' not found; columns: {list(df.columns)}")
    y = binary_label(df.pop(label_col))

    for c in spec.get("binary_columns", []):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    drop = [c for c in spec.get("drop", []) if c in df.columns]
    missing = sorted(set(spec.get("drop", [])) - set(drop))
    if missing:
        raise KeyError(f"{name}: configured drop columns not present: {missing}")
    df = df.drop(columns=drop)
    report["dropped_identifier_or_label_adjacent"] = drop

    df = df.replace([np.inf, -np.inf], np.nan)
    min_frac = float(cfg["cleaning"]["numeric_coercion_min_fraction"])
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna().astype(str).head(2000)
            if len(sample) and sample.str.match(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$").mean() > min_frac:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    thr = float(cfg["cleaning"]["missingness_drop_threshold"])
    high_missing = df.columns[df.isna().mean() >= thr].tolist()
    df = df.drop(columns=high_missing)
    constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=constant)
    report["dropped_high_missingness"] = high_missing
    report["dropped_constant"] = constant

    df[TARGET] = y.to_numpy()
    if cfg["split"].get("deduplicate", True):
        before = len(df)
        df = df.drop_duplicates(keep="first", ignore_index=True)
        report["exact_duplicates_removed"] = int(before - len(df))
    report["rows_after_cleaning"] = int(len(df))
    report["columns_after_cleaning"] = [c for c in df.columns if c != TARGET]
    return df, report


# ----------------------------------------------------------------------------- split + transform
def split(df: pd.DataFrame, random_state: int, val: float, test: float):
    from sklearn.model_selection import train_test_split

    y = df[TARGET].to_numpy()
    X = df.drop(columns=[TARGET])
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=val + test, stratify=y, random_state=random_state)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=test / (val + test), stratify=y_tmp,
                                              random_state=random_state)
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)


def fit_transformer(X_train: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

    cat = X_train.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
    num = [c for c in X_train.columns if c not in cat]
    parts = [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())]), num)]
    if cat:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      cat))
    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    X_cat = X_train.copy()
    X_cat[cat] = X_cat[cat].astype(str)
    ct.fit(X_cat)
    return ct, cat


def transform(ct, cat: list[str], X: pd.DataFrame) -> np.ndarray:
    X = X.copy()
    X[cat] = X[cat].astype(str)
    return np.asarray(ct.transform(X), dtype=np.float32)


def shap_rank(X: np.ndarray, y: np.ndarray, fs: dict) -> np.ndarray:
    """Mean |SHAP| of a random forest fitted on (a subsample of) the training partition."""
    import shap
    from sklearn.ensemble import RandomForestClassifier

    rs = int(fs["random_state"])
    if len(X) > int(fs["max_samples"]):
        idx = np.random.default_rng(rs).choice(len(X), size=int(fs["max_samples"]), replace=False)
        X, y = X[idx], y[idx]
    rf = RandomForestClassifier(n_estimators=int(fs["rf_n_estimators"]), max_depth=int(fs["rf_max_depth"]),
                                random_state=rs, n_jobs=-1).fit(X, y)
    sv = shap.TreeExplainer(rf).shap_values(X, check_additivity=False)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    if sv.ndim == 3:  # (n, features, classes)
        sv = sv[..., 1]
    return np.abs(sv).mean(axis=0)


def prepare(name: str, out_dir: Path | None = None) -> dict:
    """Full Section 4.1 pipeline for one dataset; returns the manifest."""
    cfg = config()
    out_dir = out_dir or DATA_DIR / "processed" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    df, report = clean(name, load_raw(name))
    s = cfg["split"]
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split(df, int(s["random_state"]), float(s["val"]), float(s["test"]))

    ct, cat = fit_transformer(X_tr)
    names = [str(n) for n in ct.get_feature_names_out()]
    A_tr, A_va, A_te = (transform(ct, cat, X) for X in (X_tr, X_va, X_te))

    imp = shap_rank(A_tr, y_tr, cfg["feature_selection"])
    order = np.argsort(-imp, kind="stable")[: int(cfg["feature_selection"]["top_k"])]
    selected = [names[i] for i in order]

    files = {}
    for part, A, y in (("train", A_tr, y_tr), ("val", A_va, y_va), ("test", A_te, y_te)):
        frame = pd.DataFrame(A[:, order], columns=selected)
        frame[TARGET] = y.astype(np.int8)
        path = out_dir / f"{part}.parquet"
        frame.to_parquet(path, index=False)
        files[part] = {"rows": int(len(frame)), "benign": int((y == 0).sum()), "anomaly": int((y == 1).sum()),
                       "sha256": sha256_file(path)}

    # Diagnostic only (nothing is removed here): after projection onto the 12 selected features,
    # distinct raw records can coincide. Report how much of the test set shares a feature vector with train.
    keys = {p: pd.util.hash_pandas_object(pd.DataFrame(A[:, order]), index=False).to_numpy()
            for p, A in (("train", A_tr), ("test", A_te))}
    overlap = {
        "test_rows_with_feature_vector_in_train": float(np.isin(keys["test"], keys["train"]).mean()),
        "test_rows_duplicated_within_test": float(pd.Series(keys["test"]).duplicated(keep="first").mean()),
    }

    spec = cfg["datasets"][name]
    manifest = {
        "dataset": name, "source": {"repo": spec["repo"], "revision": spec["revision"], "files": spec["files"]},
        "cleaning": report, "split": s, "categorical_columns": cat,
        "n_features_before_selection": len(names),
        "selected_features": selected,
        "selected_mean_abs_shap": {names[i]: float(imp[i]) for i in order},
        "selected_feature_overlap_diagnostic": overlap,
        "files": files,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


# ----------------------------------------------------------------------------- loading processed splits
def load_split(name: str, part: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_parquet(DATA_DIR / "processed" / name / f"{part}.parquet")
    feats = [c for c in df.columns if c != TARGET]
    return df[feats].to_numpy(np.float32), df[TARGET].to_numpy(np.int64), feats
