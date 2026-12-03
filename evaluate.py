"""Evaluate or aggregate unpaired generation runs against Z-score training windows."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .data import validate_zscore_scaler
from .evaluation_reference import (
    CCF_MODE, PROTOCOL_VERSION, REFERENCE_ROOT, fingerprint, prepare_reference, sample_indices,
    scaler_parameters, write_evaluation_json,
)
from .quality_metrics import (
    QUALITY_METRICS, PSD_MODE, acf_distance, lagged_ccf_distance, mmd2_rbf,
    psd_distance, validate_windows, wasserstein_marginal,
)
from .utils import file_sha256, load_config, load_json
from .vct_runs import METADATA_FILE, read_vct_generated

RESULT_FILE = "eval_metrics_v2.json"
EFFICIENCY_FILE = "eval_efficiency_v2.json"


def _optional_metadata(path):
    return load_json(path) if path.is_file() else {}


def _verify_training_data(data, manifest):
    expected = {
        "num_rows": manifest["num_rows"],
        "num_variables": manifest["num_variables"],
        "variable_names": manifest["variable_names"],
        "seq_len": manifest["seq_len"],
        "split": manifest["split_fractions"],
        "split_sizes": {name: end - start for name, (start, end) in manifest["split_row_bounds"].items()},
    }
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError("Training metadata disagrees with the dataset columns, window length or chronological split")
    if "dataset_sha256" in data and data["dataset_sha256"] != manifest["dataset_sha256"]:
        raise ValueError("Training dataset SHA-256 disagrees with the frozen evaluation dataset")
    if data.get("segment_start_rows", []) != manifest.get("segment_start_rows", []):
        raise ValueError("Training segment boundaries disagree with the frozen evaluation protocol")


def _training_provenance(run_dir, gm, vae_meta):
    recorded_seeds = gm.get("training_seeds", {})
    denoiser_meta = _optional_metadata(run_dir / "ct_meta.json")
    checkpoints = {}
    for component, meta, stem in (
            ("vae", vae_meta, "vae"), ("denoiser", denoiser_meta, "ct"), ("baseline", {}, "baseline")
    ):
        if component == "denoiser" and gm.get("generation_type") == "prior":
            continue
        path = run_dir / f"{stem}_best.pt"
        sha256 = gm.get(f"{stem}_checkpoint_sha256")
        if sha256 and path.is_file() and file_sha256(path) != sha256:
            raise ValueError(f"Generation metadata does not match checkpoint {path}")
        seed = recorded_seeds.get(component, meta.get("seed"))
        if component in recorded_seeds and "seed" in meta and seed != meta["seed"]:
            raise ValueError(f"Generation metadata does not match {component} training seed")
        if sha256 or seed is not None:
            checkpoints[component] = {"sha256": sha256, "seed": seed}
    return checkpoints


def _read_generated(run_dir, manifest, *, vct_metadata=None):
    """Read the full pool in Z-score space and record the fidelity subset."""
    meta_path = run_dir / "generation_meta.json"
    if vct_metadata is not None or (not meta_path.is_file() and (run_dir / METADATA_FILE).is_file()):
        return read_vct_generated(run_dir, manifest, vct_metadata)
    meta_hash = file_sha256(meta_path)
    gm = load_json(meta_path)
    vae_meta = _optional_metadata(run_dir / "vae_meta.json")
    data = gm.get("training_data", vae_meta.get("data"))
    if data:
        _verify_training_data(data, manifest)
    denoiser_data = gm.get("denoiser_training_data")
    if denoiser_data:
        _verify_training_data(denoiser_data, manifest)
    names = gm.get("variable_names", (data or {}).get("variable_names"))
    if names != manifest["variable_names"]:
        raise ValueError("Generation metadata must identify the dataset's exact variable order")
    layout = gm.get("layout", "BKL" if data else None)
    if layout != "BKL":
        raise ValueError("Generation metadata must declare BKL layout")
    seed = gm.get("seed")
    if type(seed) is not int or seed < 0:
        raise ValueError("generation_meta.json must record a nonnegative generation seed")

    outputs = gm.get("outputs")
    candidates = ("generated_norm.npy", "generated_raw.npy")
    if outputs is None:
        outputs = {name: None for name in candidates if (run_dir / name).is_file()}
    filename = next((name for name in candidates if name in outputs), None)
    if filename is None:
        raise ValueError("Generation metadata has neither generated_norm.npy nor generated_raw.npy")
    path = run_dir / filename
    pool_hash = file_sha256(path)
    pool = np.load(path, allow_pickle=False)
    recorded_hash = gm.get("outputs_sha256", {}).get(filename)
    if file_sha256(path) != pool_hash or (recorded_hash and recorded_hash != pool_hash):
        raise ValueError(f"Generation file fingerprint failed verification: {path}")
    shape = (manifest["num_variables"], manifest["seq_len"])
    validate_windows(pool, "generated pool", shape)
    if gm.get("num_samples") != len(pool):
        raise ValueError("Generated pool count disagrees with generation metadata")
    for reported in (gm.get("shape"), outputs[filename]):
        if reported is not None and list(reported) != list(pool.shape):
            raise ValueError("Generated pool shape disagrees with generation metadata")
    count = min(len(pool), manifest["reference_count"])
    indices = sample_indices(len(pool), count, manifest["evaluation_subset_seed"])
    gen = pool.astype(np.float64)
    warnings = []
    if not data or "dataset_sha256" not in data:
        warnings.append("Training dataset fingerprint unavailable")
    if not recorded_hash:
        warnings.append("Generated file fingerprint was calculated at evaluation time only")
    source_scaler_fingerprint = None
    if filename == "generated_norm.npy":
        source_path = run_dir / "scaler.joblib"
        source_hash = file_sha256(source_path)
        expected_hash = gm.get("scaler_sha256")
        if expected_hash and source_hash != expected_hash:
            raise ValueError("Source scaler does not match generation metadata")
        source = joblib.load(source_path)
        if not isinstance(source, (StandardScaler, MinMaxScaler)) or getattr(source, "n_features_in_", None) != shape[
            0]:
            raise ValueError("Normalized samples require a fitted scaler matching the declared columns")
        if gm.get("normalization") == "z_score" or isinstance(source, StandardScaler):
            validate_zscore_scaler(source, shape[0])
        source_scaler_fingerprint = fingerprint(scaler_parameters(source))
        if source_scaler_fingerprint == manifest["scaler_fingerprint"]:
            mapping = "shared_zscore"
        else:
            if not expected_hash:
                raise ValueError(
                    "Different source scaler lacks a generation-time fingerprint; provide verified raw output")
            flat = gen.transpose(0, 2, 1).reshape(-1, shape[0])
            gen = source.inverse_transform(flat).reshape(len(gen), shape[1], shape[0]).transpose(0, 2, 1)
            mapping = "source_normalized_to_raw_to_zscore"
    else:
        mapping = "raw_to_zscore"
    if mapping != "shared_zscore":
        normalization = manifest["normalization"]
        gen -= np.asarray(normalization["mean"])[None, :, None]
        gen /= np.asarray(normalization["scale"])[None, :, None]

    if file_sha256(meta_path) != meta_hash:
        raise ValueError("Generation metadata changed during evaluation")
    provenance = {
        "generation_seed": seed,
        "generation_meta_sha256": meta_hash,
        "checkpoints": _training_provenance(run_dir, gm, vae_meta),
        "method": gm.get("method", vae_meta.get("model")),
        "generation_type": gm.get("generation_type"),
        "schedule": (
            gm.get("sigmas") if gm.get("generation_type") == "ict"
            else gm.get("sampling_steps", gm.get("ddpm_steps"))
        ),
        "generated_pool_file": filename,
        "generated_pool_sha256": pool_hash,
        "generated_pool_count": len(pool),
        "generated_window_indices": indices.tolist(),
        "source_scaler_fingerprint": source_scaler_fingerprint,
        "scale_mapping": mapping,
        "warnings": warnings,
    }
    if gm.get("sampler"):
        provenance["sampler"] = gm["sampler"]
    return validate_windows(gen, "generated Z-score windows", shape), provenance, gm


def _efficiency(gm, provenance, protocol_id):
    measured = gm.get("efficiency")
    result = dict(measured or {
        "status": "legacy_reported",
        "nfe": None if gm.get("generation_type") == "prior" else gm.get("nfe"),
        "generation_time_s": gm.get("generation_time_s"),
        "peak_gpu_memory_mib": gm.get("peak_gpu_memory_mb"),
        "device": gm.get("device"),
        "batch_size": gm.get("batch_size"),
        "timed_scope": gm.get("timed_scope"),
    })
    seconds = result.get("generation_time_s")
    if isinstance(seconds, (int, float)) and seconds > 0 and np.isfinite(seconds):
        result["windows_per_second"] = provenance["generated_pool_count"] / seconds
    return {
        **result,
        "protocol_id": protocol_id,
        "generation_seed": provenance["generation_seed"],
        "generated_pool_sha256": provenance["generated_pool_sha256"],
        "num_samples": provenance["generated_pool_count"],
    }


def _quality_results(real, gen, manifest):
    if manifest.get("ccf_mode") != CCF_MODE:
        raise ValueError("CCF protocol mismatch: rebuild the evaluation reference")
    if manifest.get("psd_mode") != PSD_MODE:
        raise ValueError("PSD protocol mismatch: rebuild the evaluation reference")
    wd = wasserstein_marginal(real, gen)
    acf, real_constant, gen_constant = acf_distance(real, gen, manifest["acf_lags"], diagnostics=True)
    ccf, by_lag, constant_sides = lagged_ccf_distance(real, gen, manifest["ccf_lags"], diagnostics=True)
    sigma = manifest["mmd_bandwidth"]["sigma"]
    mmd = mmd2_rbf(real, gen, sigma, manifest["mmd_block_size"])
    psd, psd_diagnostics = psd_distance(real, gen, diagnostics=True)
    if not np.isfinite([wd, acf, ccf, mmd, psd]).all():
        raise ValueError("Quality metrics must be finite")
    positive_lags = [h for h in by_lag if h > 0]
    degenerate = np.flatnonzero((gen_constant >= 0.5) & (gen_constant > real_constant))
    result = {
        "n_real": len(real),
        "n_gen": len(gen),
        "WD": wd,
        "ACF_Dist": acf,
        "CCF_Dist": ccf,
        "MMD2": mmd,
        "PSD_Dist": psd,
        "psd_mode": manifest["psd_mode"],
        "psd_settings": manifest["psd_settings"],
        "psd_diagnostics": {
            "variable_names": manifest["variable_names"],
            **psd_diagnostics,
        },
        "CCF0_Dist": by_lag.get(0),
        "CCF_positive_lags_Dist": float(np.mean([by_lag[h] for h in positive_lags])) if positive_lags else None,
        "CCF_by_lag": by_lag,
        "mmd_sigma": sigma,
        "mmd_gamma": manifest["mmd_bandwidth"]["gamma"],
        "acf_constant_window_share": {"real": real_constant.tolist(), "generated": gen_constant.tolist()},
        "acf_degenerate_generated_share_threshold": 0.5,
        "acf_degenerate_variables": [manifest["variable_names"][i] for i in degenerate],
        "ccf_constant_variables_by_lag": constant_sides,
        "ccf_mode": manifest["ccf_mode"],
    }
    if set(positive_lags) == set(range(1, 9)):
        result["CCF_lag1_8_Dist"] = result["CCF_positive_lags_Dist"]
    return result


def _write_fidelity(output_dir, manifest, manifest_path, quality, provenance, gm):
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_id": manifest["protocol_id"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "dataset_sha256": manifest["dataset_sha256"],
        "scaler_fingerprint": manifest["scaler_fingerprint"],
        "normalization": manifest["normalization"],
        "reference_split": manifest["reference_split"],
        "real_windows_sha256": manifest["real_windows_sha256"],
        "real_window_indices": manifest["real_window_indices"],
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in
                        ("evaluate.py", "quality_metrics.py", "evaluation_reference.py", "data.py", "vct_runs.py")},
        **quality,
        "generation": {**provenance, "evaluation_subset_seed": manifest["evaluation_subset_seed"]},
    }
    write_evaluation_json(output_dir / EFFICIENCY_FILE, _efficiency(gm, provenance, manifest["protocol_id"]))
    write_evaluation_json(output_dir / RESULT_FILE, result)
    print("[eval]", {key: round(result[key], 6) for key in QUALITY_METRICS}, f"N={result['n_real']}")
    for warning in provenance["warnings"]:
        print(f"[eval] warning: {warning}")
    return result


def evaluate(cfg, run_dir, *, reference_root=REFERENCE_ROOT):
    run_dir = Path(run_dir)
    manifest, real, manifest_path = prepare_reference(cfg, reference_root)
    gen, provenance, gm = _read_generated(run_dir, manifest)
    quality = _quality_results(real, gen[provenance["generated_window_indices"]], manifest)
    return _write_fidelity(run_dir, manifest, manifest_path, quality, provenance, gm)


def aggregate(cfg, run_dirs, output, mode, *, reference_root=REFERENCE_ROOT):
    if mode not in ("training", "sampling"):
        raise ValueError("Aggregation mode must be training or sampling")
    manifest, _, manifest_path = prepare_reference(cfg, reference_root)
    expected_seeds = set(manifest["training_seeds"])
    manifest_sha256 = file_sha256(manifest_path)
    if len(run_dirs) != len(expected_seeds) or len(expected_seeds) < 2:
        raise ValueError(f"Provide one run for each configured seed: {sorted(expected_seeds)}")
    runs = {}
    methods, pools, versions = set(), set(), set()
    component_hashes = {}
    component_sets = set()
    for run_dir in run_dirs:
        path = Path(run_dir) / RESULT_FILE
        result = load_json(path)
        if result["manifest_sha256"] != manifest_sha256 or result["protocol_id"] != manifest["protocol_id"]:
            raise ValueError(f"Incompatible evaluation protocol in {path}")
        if result.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(f"Unexpected protocol version in {path}")
        if result.get("psd_mode") != PSD_MODE or result.get("psd_settings") != manifest["psd_settings"]:
            raise ValueError(f"Incompatible PSD protocol in {path}")
        for key in QUALITY_METRICS:
            value = result.get(key)
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(f"Missing or invalid metric {key} in {path}")
            if key == "PSD_Dist" and value < 0:
                raise ValueError(f"Negative PSD distance in {path}")
        if result.get("n_real") != manifest["reference_count"] or result.get("n_gen") != manifest["reference_count"]:
            raise ValueError(f"Unequal or incompatible fidelity sample counts in {path}")
        versions.add(fingerprint(result["code_sha256"]))
        generation = result["generation"]
        generation_meta = path.parent / generation.get("generation_meta_file", "generation_meta.json")
        if generation_meta.is_file() and file_sha256(generation_meta) != generation["generation_meta_sha256"]:
            raise ValueError(f"Generation metadata changed since evaluation: {generation_meta}")
        if generation["method"] is None or not generation["generation_type"]:
            raise ValueError(f"Aggregation requires method and generation type in {path}")
        methods.add(fingerprint([generation.get(key) for key in ("method", "generation_type", "schedule", "sampler")]))
        pools.add(generation["generated_pool_sha256"])
        checkpoints = generation["checkpoints"]
        if not checkpoints or any(not item["sha256"] for item in checkpoints.values()):
            raise ValueError(f"Aggregation requires checkpoint fingerprints in {path}")
        component_sets.add(frozenset(checkpoints))
        checkpoint_seeds = {item["seed"] for item in checkpoints.values()}
        for component, item in checkpoints.items():
            component_hashes.setdefault(component, set()).add(item["sha256"])
        if mode == "training":
            if len(checkpoint_seeds) != 1 or None in checkpoint_seeds:
                raise ValueError(f"Training aggregation requires a shared training seed for all stages in {path}")
            seed = next(iter(checkpoint_seeds))
        else:
            seed = generation["generation_seed"]
        if seed in runs:
            raise ValueError(f"Duplicate {mode} seed {seed}")
        runs[seed] = {"result_path": str(path), **{key: result[key] for key in QUALITY_METRICS}}

    if set(runs) != expected_seeds:
        raise ValueError(f"Expected {mode} seeds {sorted(expected_seeds)}, got {sorted(runs)}")
    if len(methods) != 1 or len(versions) != 1 or len(pools) != len(runs):
        raise ValueError("Aggregation requires the same method, schedule and code with distinct generated pools")
    if len(component_sets) != 1:
        raise ValueError("Runs have different checkpoint components")
    required_hash_count = len(runs) if mode == "training" else 1
    if any(len(hashes) != required_hash_count for hashes in component_hashes.values()):
        raise ValueError(f"Checkpoint fingerprints do not support {mode} aggregation")
    runs = dict(sorted(runs.items()))
    quality = {}
    for name in QUALITY_METRICS:
        values = [row[name] for row in runs.values()]
        quality[name] = {"mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1))}
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": manifest_sha256,
        "seed_mode": mode,
        "seeds": list(runs),
        "runs": runs,
        "quality": quality,
    }
    write_evaluation_json(output, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-dir")
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--aggregate", nargs="+", metavar="RUN_DIR")
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--aggregate-mode", choices=("training", "sampling"), default="training")
    parser.add_argument("--output", type=Path, help="Output JSON for --aggregate")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.prepare:
        manifest, _, path = prepare_reference(cfg, args.reference_root)
        print(f"[eval] {path}  K={manifest['num_variables']}  N={manifest['reference_count']}")
    elif args.aggregate:
        if args.output is None:
            parser.error("--aggregate requires --output")
        aggregate(cfg, args.aggregate, args.output, args.aggregate_mode, reference_root=args.reference_root)
        print(f"[eval] {args.output}")
    else:
        evaluate(cfg, args.run_dir, reference_root=args.reference_root)


if __name__ == "__main__":
    main()
