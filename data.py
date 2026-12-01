"""CSV loading, chronological splits and normalization for generation evaluation."""

import os
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def load_raw_dataframe(csv_path):
    """Load a CSV and validate columns, dtypes and finite values."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.shape[0] < 2:
        raise ValueError(f"Dataset has too few rows ({df.shape[0]}): {csv_path}")
    if df.shape[1] < 2:
        raise ValueError(f"Dataset has too few columns ({df.shape[1]}): {csv_path}")
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Non-numeric column {col!r} in {csv_path}")
    if df.isna().any().any():
        raise ValueError(f"Dataset contains NaN values: {csv_path}")
    if np.isinf(df.to_numpy(dtype=np.float64)).any():
        raise ValueError(f"Dataset contains Inf values: {csv_path}")
    return df


def read_evaluation_frame(cfg_data):
    columns = cfg_data.get("columns")
    if columns is None:
        return load_raw_dataframe(cfg_data.path)
    frame = pd.read_csv(cfg_data.path).dropna().loc[:, columns]
    if min(frame.shape) < 2:
        raise ValueError("Evaluation needs at least two rows and two variables")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError("Evaluation columns must be numeric")
    return frame


def chronological_split(n, split, *, rounding="round"):
    """Return contiguous train/val/test index arrays (chronological order)."""
    split = [float(x) for x in split]
    if rounding == "floor":
        if sum(split) > 1.0 + 1e-8:
            raise ValueError(f"split fractions must sum to at most 1, got {split}")
        train_end, val_count, test_count = (int(n * fraction) for fraction in split)
        val_end = train_end + val_count
        test_end = val_end + test_count
    elif rounding == "round":
        if abs(sum(split) - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1, got {split}")
        train_end = int(round(n * split[0]))
        val_end = train_end + int(round(n * split[1]))
        test_end = n
    else:
        raise ValueError(f"Unsupported split rounding: {rounding}")
    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, test_end)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"split {split} yields an empty partition for n={n}")
    return train_idx, val_idx, test_idx


def build_scaler(train_raw, feature_range=None):
    """Fit the training Z-score scaler, with an explicit range for legacy callers."""
    if feature_range is not None:
        return MinMaxScaler(feature_range=tuple(feature_range)).fit(train_raw)
    return StandardScaler().fit(np.asarray(train_raw, dtype=np.float64))


def validate_zscore_scaler(scaler, num_variables):
    if (not isinstance(scaler, StandardScaler) or not scaler.with_mean or not scaler.with_std
            or getattr(scaler, "n_features_in_", None) != num_variables):
        raise ValueError("Expected a fitted Z-score scaler matching the model's variable count")


def load_segment_starts(cfg_data, source_hash, num_rows):
    """Validate zero-based break rows against the exact CSV they describe."""
    segments = cfg_data.get("segments")
    if segments is None:
        return []
    if segments.get("dataset_sha256") != source_hash:
        raise ValueError("Segment boundaries do not match the dataset SHA-256")
    starts = segments.get("starts")
    if not isinstance(starts, list):
        raise ValueError("Segment starts must be a list of row indices")
    if any(isinstance(row, bool) or not isinstance(row, Integral)
           or not 0 < row < num_rows for row in starts):
        raise ValueError("Segment starts must be integer row indices inside the dataset")
    if list(starts) != sorted(set(starts)):
        raise ValueError("Segment starts must be strictly increasing")
    return [int(row) for row in starts]


def split_indices_from_column(csv_path, column, names=("train", "val", "test")):
    """Return contiguous row indices for each named split in a CSV column."""
    labels = pd.read_csv(csv_path)[column].astype(str).str.strip().to_numpy()
    rows = {}
    for name in names:
        indices = np.flatnonzero(labels == name)
        if indices.size == 0:
            raise ValueError(f"Split column {column!r} has no {name!r} rows")
        expected = np.arange(indices[0], indices[-1] + 1)
        if not np.array_equal(indices, expected):
            raise ValueError(f"Split column {column!r} has non-contiguous {name!r} rows")
        rows[name] = indices
    return rows


def window_start_rows(start, stop, seq_len, stride, segment_starts=()):
    """Return window start rows inside the split, restarting stride at each gap."""
    bounds = [start, *(row for row in segment_starts if start < row < stop), stop]
    return [row for first, end in zip(bounds, bounds[1:])
            for row in range(first, end - seq_len + 1, stride)]
