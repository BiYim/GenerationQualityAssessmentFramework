"""Read VCT-TimeSeries generation artifacts in the shared Z-score space."""

import numpy as np

from .evaluation_reference import fingerprint, sample_indices
from .quality_metrics import validate_windows
from .utils import file_sha256, load_json

METADATA_FILE = "generation_metadata.json"
RAW_FILE = "generated_original.npy"
NORMALIZED_FILE = "generated_normalized.npy"


def load_vct_pool(run_dir, names, length, fallback=None):
    metadata_path = run_dir / METADATA_FILE
    metadata_hash = file_sha256(metadata_path) if metadata_path.is_file() else None
    metadata = load_json(metadata_path) if metadata_hash else fallback
    if metadata is None:
        raise FileNotFoundError(metadata_path)
    signature = metadata["data_signature"]
    if signature["channels"] != names or signature["sequence_length"] != length:
        raise ValueError("Generation metadata disagrees with the evaluation columns or window length")
    if fallback is not None and any(
            value != fallback["data_signature"].get(key) for key, value in signature.items()
    ):
        raise ValueError("Generation data signature disagrees with the model configuration")
    seed = metadata["sampling_seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("Generation seed must be a nonnegative integer")

    path = run_dir / RAW_FILE
    if not path.is_file():
        path = run_dir / NORMALIZED_FILE
    pool_hash = file_sha256(path)
    recorded_hash = metadata.get("files", {}).get(path.name)
    shape = (len(names), length)
    pool = validate_windows(np.load(path, allow_pickle=False), "generated pool", shape)
    if file_sha256(path) != pool_hash or (recorded_hash and recorded_hash != pool_hash):
        raise ValueError(f"Generation file fingerprint failed verification: {path}")
    if metadata_hash and file_sha256(metadata_path) != metadata_hash:
        raise ValueError("Generation metadata changed during evaluation")
    return pool, path, pool_hash, recorded_hash, metadata, metadata_hash


def read_vct_generated(run_dir, manifest, fallback=None):
    shape = (manifest["num_variables"], manifest["seq_len"])
    pool, path, pool_hash, recorded_hash, metadata, metadata_hash = load_vct_pool(
        run_dir, manifest["variable_names"], shape[1], fallback
    )
    pool = pool.astype(np.float64)
    mapping = "raw_to_zscore"
    scaler_fingerprint = None
    if path.name == NORMALIZED_FILE:
        signature = metadata["data_signature"]
        source_mean = np.asarray(signature["mean"], dtype=np.float64).reshape(-1)
        source_std = np.asarray(signature["std"], dtype=np.float64).reshape(-1)
        if (source_mean.shape != (shape[0],) or source_std.shape != (shape[0],)
                or not np.isfinite(source_mean).all() or not np.isfinite(source_std).all()
                or np.any(source_std <= 0)):
            raise ValueError("Invalid training mean or standard deviation in generation metadata")
        pool *= source_std[None, :, None]
        pool += source_mean[None, :, None]
        scaler_fingerprint = fingerprint({"mean": source_mean.tolist(), "scale": source_std.tolist()})
        mapping = "source_normalized_to_raw_to_zscore"
    normalization = manifest["normalization"]
    pool -= np.asarray(normalization["mean"])[None, :, None]
    pool /= np.asarray(normalization["scale"])[None, :, None]
    warnings = []
    if metadata_hash is None:
        warnings.append("Generation metadata unavailable; using the supplied model configuration")
    if not recorded_hash:
        warnings.append("Generated file fingerprint was calculated at evaluation time only")
    checkpoint_hash = metadata.get("checkpoint_sha256")
    checkpoints = (
        {"generator": {"sha256": checkpoint_hash, "seed": metadata.get("training_seed")}}
        if checkpoint_hash else {}
    )
    sampling = metadata.get("sampling", {})
    count = min(len(pool), manifest["reference_count"])
    provenance = {
        "generation_seed": metadata["sampling_seed"],
        "generation_meta_file": METADATA_FILE,
        "generation_meta_sha256": metadata_hash,
        "checkpoints": checkpoints,
        "method": metadata.get("variant", metadata.get("model")),
        "generation_type": sampling.get("method", metadata.get("producer", "vct")),
        "schedule": sampling.get("sigmas", sampling.get("n_iters")),
        "generated_pool_file": path.name,
        "generated_pool_sha256": pool_hash,
        "generated_pool_count": len(pool),
        "generated_window_indices": sample_indices(len(pool), count, manifest["evaluation_subset_seed"]).tolist(),
        "source_scaler_fingerprint": scaler_fingerprint,
        "scale_mapping": mapping,
        "warnings": warnings,
    }
    if "use_ema" in sampling:
        provenance["sampler"] = {"use_ema": sampling["use_ema"]}
    gm = {
        "generation_time_s": sampling.get("generation_seconds"),
        "nfe": sampling.get("nfe", sampling.get("n_iters")),
    }
    return validate_windows(pool, "generated Z-score windows", shape), provenance, gm
