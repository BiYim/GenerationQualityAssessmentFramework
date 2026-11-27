"""Evaluate generation fidelity and utility in the shared training Z-score space."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data import TimeSeriesData
from ..utils import file_sha256, load_config
from .evaluate import _quality_results, _read_generated
from .evaluation_reference import (
    REFERENCE_ROOT, _integer, _window_array, code_path, fingerprint,
    prepare_reference, scaler_parameters, write_evaluation_json,
)
from .learned_metrics import soft_sensor_augmentation, timegan_discriminative

RESULT_FILE = "eval_metrics_zscore_v3.json"
PROTOCOL_VERSION = "generation_quality_zscore_train_learned_v5"


def _positive_float(value, name):
    if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _settings(cfg, data, manifest):
    learned = cfg.get("evaluation", {}).get("learned_metrics", {})
    discriminator = learned.get("discriminator", {})
    sensor = learned.get("soft_sensor", {})
    seeds = [_integer(seed, "metric seed", 0) for seed in learned.get("seeds", [0, 1, 2])]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Learned metric seeds must be a nonempty list of distinct integers")
    names = sensor.get("target_columns", [data.variable_names[data.quality_index]])
    if (not isinstance(names, list) or not names or any(name not in data.variable_names for name in names)
            or len(set(names)) != len(names) or len(names) == data.num_variables):
        raise ValueError("soft_sensor.target_columns must be distinct CSV column names with processes remaining")
    return {
        "parent_protocol_id": manifest["protocol_id"],
        "discriminator": {
            "seeds": seeds,
            "hidden_size": data.num_variables // 2,
            "steps": _integer(discriminator.get("steps", 2000), "discriminator steps", 1),
            "batch_size": 128,
            "lr": 0.001,
            "validation_interval": _integer(discriminator.get("validation_interval", 50),
                                            "discriminator validation interval", 1),
            "patience": _integer(discriminator.get("patience", 10), "discriminator patience", 1),
            "subset_seed": manifest["evaluation_subset_seed"],
            "real_split": "stratified_from_original_train",
            "synthetic_fractions": manifest["split_fractions"],
            "generation_ratio": manifest["generation_ratio"],
            "shuffle": True,
            "validation_loss": "sum_of_class_mean_bce",
            "accuracy": "balanced_accuracy",
        },
        "soft_sensor": {
            "seeds": seeds,
            "hidden_size": _integer(sensor.get("hidden_size", 32), "soft sensor hidden_size", 1),
            "epochs": _integer(sensor.get("epochs", 40), "soft sensor epochs", 1),
            "patience": _integer(sensor.get("patience", 8), "soft sensor patience", 1),
            "batch_size": _integer(sensor.get("batch_size", 64), "soft sensor batch_size", 1),
            "lr": _positive_float(sensor.get("lr", 0.001), "soft sensor lr"),
            "target_columns": names,
            "target_indices": [data.variable_names.index(name) for name in names],
            "subset_seed": manifest["evaluation_subset_seed"],
            "shuffle": True,
            "quality_history_lag": 1,
            "validation_loss": "real_validation_mse",
        },
    }


def _zscore_inputs(data, manifest, generated):
    raw = data.raw.astype(np.float64)
    normalization = manifest["normalization"]
    raw_to_zscore = (raw - normalization["mean"]) / normalization["scale"]
    starts = {key: np.asarray(rows) for key, rows in manifest["split_window_start_rows"].items()}
    if min(len(rows) for rows in starts.values()) < 2:
        raise ValueError("Z-score evaluation needs at least two existing windows in every real partition")
    windows = {split: _window_array(raw_to_zscore, manifest["seq_len"], rows, 0) for split, rows in starts.items()}
    return windows, generated, starts, normalization


def evaluate_zscore(cfg, run_dir, *, device="cpu", reference_root=REFERENCE_ROOT, output=None):
    run_dir = Path(run_dir)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for evaluation but is unavailable")

    manifest, real, manifest_path = prepare_reference(cfg, reference_root)
    generated, generation, _ = _read_generated(run_dir, manifest)
    data = TimeSeriesData(cfg)
    if (data.dataset_sha256 != manifest["dataset_sha256"]
            or fingerprint(scaler_parameters(data.scaler)) != manifest["scaler_fingerprint"]):
        raise ValueError("Soft-sensor training data or scaler disagree with the frozen training reference")
    settings = _settings(cfg, data, manifest)
    windows, synthetic, starts, normalization = _zscore_inputs(data, manifest, generated)
    quality = _quality_results(real, synthetic[generation["generated_window_indices"]], manifest)
    discr = timegan_discriminative({"train": windows["train"]}, synthetic, settings["discriminator"], device)
    sensor = settings["soft_sensor"]
    augmentation = soft_sensor_augmentation(
        windows["train"], windows["val"], windows["test"], synthetic,
        sensor["target_indices"], sensor["target_columns"], sensor, device,
    )
    protocol = {"protocol_version": PROTOCOL_VERSION, "settings": settings,
                "normalization": normalization, "mmd_bandwidth": manifest["mmd_bandwidth"]}
    result = {
        **protocol,
        "protocol_id": fingerprint(protocol),
        "manifest_sha256": file_sha256(manifest_path),
        "dataset_sha256": manifest["dataset_sha256"],
        "split_row_bounds": manifest["split_row_bounds"],
        "reference_split": manifest["reference_split"],
        "real_window_indices": manifest["real_window_indices"],
        "real_windows_sha256": manifest["real_windows_sha256"],
        "test_target_rows": (starts["test"] + manifest["seq_len"] - 1).tolist(),
        "code_sha256": {name: file_sha256(code_path(name)) for name in
                        ("evaluate_zscore.py", "learned_metrics.py", "quality_metrics.py", "evaluate.py",
                         "evaluation_reference.py", "data.py")},
        "torch_version": str(torch.__version__),
        "device": str(device),
        "torch_cpu_threads": torch.get_num_threads(),
        "generation": generation,
        **quality,
        "Discriminative_Score": discr["score"]["mean"],
        "discriminative": discr,
        "soft_sensor_augmentation": augmentation,
    }
    path = Path(output) if output is not None else run_dir / RESULT_FILE
    write_evaluation_json(path, result)
    print(f"[zscore] Discriminative_Score={result['Discriminative_Score']:.6f}")
    for name, metrics in augmentation["target_metrics"].items():
        gain = {metric: stats["mean"] for metric, stats in metrics["gain"].items()}
        print(f"[zscore] {name} gain (positive is better): {gain}")
    print(f"[zscore] {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    evaluate_zscore(load_config(args.config), args.run_dir, device=args.device,
                    reference_root=args.reference_root, output=args.output)


if __name__ == "__main__":
    main()
