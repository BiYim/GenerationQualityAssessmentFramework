"""Build the shared Z-score training reference and fixed kernel."""

import hashlib
import json
import os
from math import gcd
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler

from .data import (
    build_scaler, chronological_split, load_segment_starts, read_evaluation_frame,
    split_indices_from_column, window_start_rows,
)
from .quality_metrics import (
    ACF_CONSTANT_THRESHOLD, PSD_MODE, mmd_gamma, validate_lags, validate_windows,
)
from .utils import file_sha256, load_json

PROTOCOL_VERSION = "generation_quality_zscore_train_v7"
CCF_MODE = "window_centered_pooled_lagged_pearson_offdiag"
REFERENCE_ROOT = Path(__file__).resolve().parents[2] / "runs" / "evaluation"


def fingerprint(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def array_fingerprint(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{array.dtype.str}:{array.shape}\n".encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        write(temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_evaluation_json(path, payload):
    _atomic_write(path, lambda temp: temp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    ))


def _save_reference_windows(path, windows):
    def save(temp):
        with temp.open("wb") as handle:
            np.save(handle, windows, allow_pickle=False)

    _atomic_write(path, save)


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def generation_ratio(cfg):
    ratio = cfg.get("evaluation", {}).get("generation_ratio", [1, 3])
    if not isinstance(ratio, (list, tuple)) or len(ratio) != 2:
        raise ValueError("evaluation.generation_ratio must be [real, generated]")
    real, generated = [_integer(value, "generation ratio term", 1) for value in ratio]
    divisor = gcd(real, generated)
    return [real // divisor, generated // divisor]


def generation_sample_count(train_count, ratio):
    real, generated = ratio
    return max(2, (train_count * generated + real - 1) // real)


def _settings(cfg):
    evaluation = cfg.get("evaluation", {})
    length = _integer(cfg.data.seq_len, "seq_len", 2)
    sample_count = evaluation.get("sample_count")
    if sample_count is not None:
        sample_count = _integer(sample_count, "evaluation.sample_count", 2)
    training_seeds = evaluation.get("training_seeds", evaluation.get("seeds", list(range(5))))
    training_seeds = [_integer(seed, "training seed", 0) for seed in training_seeds]
    if not training_seeds or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("evaluation.training_seeds must be nonempty and unique")
    ccf_mode = evaluation.get("ccf_mode", CCF_MODE)
    if ccf_mode != CCF_MODE:
        raise ValueError(f"This protocol requires ccf_mode={CCF_MODE}")
    psd_mode = evaluation.get("psd_mode", PSD_MODE)
    if psd_mode != PSD_MODE:
        raise ValueError(f"This protocol requires psd_mode={PSD_MODE}")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "layout": "BKL",
        "reference_split": "train",
        "evaluation_space": "z_score",
        "generation_ratio": generation_ratio(cfg),
        "seq_len": length,
        "stride": _integer(evaluation.get("stride", cfg.data.stride), "evaluation stride", 1),
        "acf_lags": validate_lags(evaluation.get("acf_lags", evaluation.get("lags", list(range(1, 9)))),
                                  length, 1, "ACF lags"),
        "acf_constant_threshold": ACF_CONSTANT_THRESHOLD,
        "ccf_lags": validate_lags(evaluation.get("ccf_lags", [0, *range(1, min(9, length))]),
                                  length, 0, "CCF lags"),
        "ccf_mode": ccf_mode,
        "psd_mode": psd_mode,
        "psd_settings": {
            "estimator": "periodogram",
            "fs": 1.0,
            "frequency_unit": "cycles_per_sample",
            "window": "boxcar",
            "nfft": length,
            "detrend": "constant",
            "return_onesided": True,
            "scaling": "density",
            "exclude_dc": True,
            "per_window_power_normalization": False,
            "reduction": "mean_windows_then_mean_absolute_over_variables_and_frequencies",
        },
        "mmd_estimator": "u_statistic_form",
        "mmd_bandwidth_source": "shared_real_train",
        "mmd_bandwidth_seed": _integer(evaluation.get("mmd_bandwidth_seed", 0), "bandwidth seed", 0),
        "mmd_bandwidth_max_windows": _integer(evaluation.get("mmd_bandwidth_max_windows", 2000),
                                              "bandwidth sample count", 2),
        "mmd_block_size": _integer(evaluation.get("mmd_block_size", 256), "MMD block size", 1),
        "evaluation_subset_seed": _integer(evaluation.get("subset_seed", 0), "subset seed", 0),
        "sample_count": sample_count,
        "training_seeds": training_seeds,
    }


def sample_indices(size, count, seed):
    """Choose the prescribed subset uniformly, preserving its original order."""
    if count > size:
        raise ValueError(f"Requested {count} windows, but only {size} are available")
    if count == size:
        return np.arange(size)
    return np.sort(np.random.default_rng(seed).choice(size, size=count, replace=False))


def _window_array(values, length, starts, first_row):
    windows = [values[row - first_row: row - first_row + length] for row in starts]
    return np.ascontiguousarray(np.stack(windows).transpose(0, 2, 1))


def scaler_parameters(scaler):
    if isinstance(scaler, StandardScaler):
        return {
            "type": type(scaler).__name__,
            "fit_rows": int(scaler.n_samples_seen_),
            "with_mean": scaler.with_mean,
            "with_std": scaler.with_std,
            **{name: getattr(scaler, name + "_").tolist() for name in ("mean", "var", "scale")},
        }
    return {
        "type": type(scaler).__name__,
        "feature_range": list(scaler.feature_range),
        "clip": bool(scaler.clip),
        "fit_rows": int(scaler.n_samples_seen_),
        **{name: getattr(scaler, name + "_").tolist()
           for name in ("scale", "min", "data_min", "data_max", "data_range")},
    }


def _bandwidth(train, indices):
    sampled = train[indices].reshape(len(indices), -1)
    distances = pdist(sampled, "euclidean")
    sigma = float(np.median(distances))
    rule = "median_all_distinct_index_pairs"
    if sigma == 0:
        positive = distances[distances > 0]
        if not len(positive):
            raise ValueError("MMD bandwidth cannot be fitted: all sampled training windows are identical")
        sigma = float(np.median(positive))
        rule = "median_positive_distances"
    return {"sigma": sigma, "gamma": mmd_gamma(sigma), "rule": rule, "train_window_indices": indices.tolist()}


def prepare_reference(cfg, reference_root=REFERENCE_ROOT):
    """Return the frozen manifest, reference windows and manifest path."""
    settings = _settings(cfg)
    source_hash = file_sha256(cfg.data.path)
    frame = read_evaluation_frame(cfg.data)
    if source_hash != file_sha256(cfg.data.path):
        raise ValueError("Dataset changed while preparing the evaluation reference")
    raw = frame.to_numpy(dtype=np.float32)
    segment_starts = load_segment_starts(cfg.data, source_hash, len(raw))
    if not np.isfinite(raw).all():
        raise ValueError("Dataset must be finite in the training float32 representation")
    if cfg.data.get("num_variables", raw.shape[1]) != raw.shape[1]:
        raise ValueError("Configured num_variables disagrees with the dataset's column count")

    names = list(frame.columns)
    split_names = ("train", "val", "test")
    split_column = cfg.data.get("split_column")
    if split_column:
        rows = split_indices_from_column(cfg.data.path, split_column, split_names)
        split = [len(rows[name]) / len(raw) for name in split_names]
        rounding = None
    else:
        split = list(cfg.data.split)
        if len(split) != 3 or any(not np.isfinite(f) or not 0 < f < 1 for f in split):
            raise ValueError("Expected three positive chronological split fractions")
        rounding = cfg.data.get("split_rounding", "round")
        rows = dict(zip(split_names, chronological_split(len(raw), split, rounding=rounding)))
    length, stride = settings["seq_len"], settings["stride"]
    starts = {
        name: window_start_rows(int(indices[0]), int(indices[-1]) + 1, length, stride, segment_starts)
        for name, indices in rows.items()
    }
    train_count = len(starts["train"])
    if train_count < 2:
        raise ValueError("Training split needs at least two evaluation windows")
    real_indices = sample_indices(train_count, settings["sample_count"] or train_count,
                                  settings["evaluation_subset_seed"])
    fit_indices = sample_indices(train_count, min(train_count, settings["mmd_bandwidth_max_windows"]),
                                 settings["mmd_bandwidth_seed"])
    generated_count = generation_sample_count(train_count, settings["generation_ratio"])
    spec = {
        **settings,
        "dataset_sha256": source_hash,
        "num_rows": len(raw),
        "num_variables": len(names),
        "variable_names": names,
        "row_order": "csv_file_order",
        "split_fractions": split,
        "split_row_bounds": {name: [int(idx[0]), int(idx[-1]) + 1] for name, idx in rows.items()},
        "ccf_ordered_pairs_per_lag": len(names) * (len(names) - 1),
    }
    if segment_starts:
        spec["segment_start_rows"] = segment_starts
    if split_column:
        spec["split_column"] = split_column
        spec["split_source"] = "column"
    if rounding is not None and rounding != "round":
        spec["split_rounding"] = rounding
    protocol_id = fingerprint(spec)
    directory = Path(reference_root) / f"{Path(cfg.data.path).stem}-{protocol_id[:16]}"
    manifest_path = directory / "manifest.json"
    reference_path = directory / "train_windows.npy"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        if manifest.get("protocol_id") != protocol_id or any(manifest.get(k) != v for k, v in spec.items()):
            raise ValueError(f"Frozen evaluation manifest does not match the requested protocol: {manifest_path}")
        if (manifest.get("real_window_indices") != real_indices.tolist()
                or manifest.get("reference_count") != len(real_indices)
                or manifest.get("default_generated_count") != generated_count
                or manifest.get("split_window_start_rows") != starts
                or fingerprint(manifest["scaler"]) != manifest.get("scaler_fingerprint")
                or fingerprint(manifest["normalization"]) != manifest.get("normalization_fingerprint")
                or manifest["mmd_bandwidth"]["train_window_indices"] != fit_indices.tolist()
                or mmd_gamma(manifest["mmd_bandwidth"]["sigma"]) != manifest["mmd_bandwidth"]["gamma"]):
            raise ValueError(f"Frozen evaluation manifest has inconsistent reference metadata: {manifest_path}")
        real = np.load(reference_path, allow_pickle=False)
        validate_windows(real, "frozen Z-score training windows", (len(names), length))
        if len(real) != len(real_indices) or array_fingerprint(real) != manifest["real_windows_sha256"]:
            raise ValueError(f"Frozen training windows failed verification: {reference_path}")
        return manifest, real, manifest_path

    train_raw = raw[rows["train"]].astype(np.float64)
    zscore = build_scaler(train_raw)
    scaler_state = scaler_parameters(zscore)
    normalization = {
        "type": "z_score",
        "fit_split": "train",
        "fit_row_bounds": spec["split_row_bounds"]["train"],
        "mean": zscore.mean_.tolist(),
        "variance": zscore.var_.tolist(),
        "scale": zscore.scale_.tolist(),
        "ddof": 0,
    }
    train = _window_array(zscore.transform(train_raw), length, starts["train"], rows["train"][0])
    validate_windows(train, "Z-score training reference")
    real = train[real_indices]
    manifest = {
        **spec,
        "protocol_id": protocol_id,
        "scaler": scaler_state,
        "scaler_fingerprint": fingerprint(scaler_state),
        "normalization": normalization,
        "normalization_fingerprint": fingerprint(normalization),
        "split_window_start_rows": starts,
        "reference_count": len(real),
        "default_generated_count": generated_count,
        "real_window_indices": real_indices.tolist(),
        "real_windows_file": reference_path.name,
        "real_windows_sha256": array_fingerprint(real),
        "mmd_bandwidth": _bandwidth(train, fit_indices),
    }
    _save_reference_windows(reference_path, real)
    write_evaluation_json(manifest_path, manifest)
    return manifest, real, manifest_path
