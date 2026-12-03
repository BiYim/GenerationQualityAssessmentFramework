"""Unpaired generation metrics for normalized [N, K, L] windows."""

from numbers import Integral

import numpy as np
from scipy.signal import periodogram
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

ACF_CONSTANT_THRESHOLD = 1e-12
PSD_MODE = "window_demeaned_periodogram_mean_l1_non_dc"
QUALITY_METRICS = ("WD", "ACF_Dist", "CCF_Dist", "MMD2", "PSD_Dist")


def validate_windows(data, name, shape=None):
    if not isinstance(data, np.ndarray) or data.ndim != 3:
        raise ValueError(f"{name} must be an ndarray with layout [N, K, L]")
    if len(data) < 2 or min(data.shape[1:]) < 1:
        raise ValueError(f"{name} needs at least two nonempty windows, got {data.shape}")
    if shape is not None and data.shape[1:] != tuple(shape):
        raise ValueError(f"{name} must have [K, L]={tuple(shape)}, got {data.shape[1:]}")
    if data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError(f"{name} must contain only finite real numbers")
    return data


def validate_lags(lags, length, minimum, name):
    if (not isinstance(lags, (list, tuple)) or not lags
            or any(isinstance(h, bool) or not isinstance(h, Integral)
                   or not minimum <= h < length for h in lags)
            or len(set(lags)) != len(lags)):
        raise ValueError(f"{name} must be distinct integers in [{minimum}, {length - 1}]")
    return [int(h) for h in lags]


def _metric_inputs(real, gen):
    validate_windows(real, "real")
    validate_windows(gen, "generated", real.shape[1:])
    return real.astype(np.float64, copy=False), gen.astype(np.float64, copy=False)


def wasserstein_marginal(real, gen):
    """Mean per-variable Wasserstein-1 distance over all observations."""
    real, gen = _metric_inputs(real, gen)
    return float(np.mean([
        wasserstein_distance(real[:, k, :].ravel(), gen[:, k, :].ravel())
        for k in range(real.shape[1])
    ]))


def _acf_matrix(data, lags):
    centered = data - data.mean(axis=2, keepdims=True)
    energy = np.square(centered).sum(axis=2)
    constant = energy <= ACF_CONSTANT_THRESHOLD
    means = []
    for lag in lags:
        numerator = (centered[:, :, :-lag] * centered[:, :, lag:]).sum(axis=2)
        coefficients = np.divide(numerator, energy, out=np.zeros_like(energy), where=~constant)
        means.append(coefficients.mean(axis=0))
    return np.stack(means, axis=1), constant.mean(axis=0)


def acf_distance(real, gen, lags, *, diagnostics=False):
    """Average window autocorrelations before comparing the two samples."""
    real, gen = _metric_inputs(real, gen)
    lags = validate_lags(lags, real.shape[2], 1, "ACF lags")
    real_acf, real_constant = _acf_matrix(real, lags)
    gen_acf, gen_constant = _acf_matrix(gen, lags)
    distance = float(np.abs(real_acf - gen_acf).mean())
    if diagnostics:
        return distance, real_constant, gen_constant
    return distance


def _center_each_window(data):
    """Center each variable within each complete BKL window."""
    data = np.asarray(data, dtype=np.float64)
    centered = data - data.mean(axis=2, keepdims=True)
    constant = np.ptp(data, axis=2) == 0
    centered[constant] = 0.0
    return centered


def _pooled_pearson(data, lag):
    _, variables, length = data.shape
    early = data[:, :, :length - lag].transpose(0, 2, 1).reshape(-1, variables)
    late = data[:, :, lag:].transpose(0, 2, 1).reshape(-1, variables)
    early_constant = np.ptp(early, axis=0) == 0
    late_constant = np.ptp(late, axis=0) == 0
    early_centered = early - early.mean(axis=0)
    late_centered = late - late.mean(axis=0)
    denom = np.outer(np.linalg.norm(early_centered, axis=0), np.linalg.norm(late_centered, axis=0))
    defined = (denom > 0) & ~early_constant[:, None] & ~late_constant[None, :]
    numerator = early_centered.T @ late_centered
    corr = np.divide(numerator, denom, out=np.zeros_like(denom), where=defined)
    return np.clip(corr, -1, 1), early_constant, late_constant


def lagged_ccf_distance(real, gen, lags, *, diagnostics=False):
    """Compare window-centered pooled lagged Pearson correlations."""
    real, gen = _metric_inputs(real, gen)
    lags = validate_lags(lags, real.shape[2], 0, "CCF lags")
    variables = real.shape[1]
    if variables < 2:
        raise ValueError("CCF requires at least two variables")
    real = _center_each_window(real)
    gen = _center_each_window(gen)
    offdiag = ~np.eye(variables, dtype=bool)
    by_lag = {}
    constants = {}
    for lag in lags:
        r, r_early, r_late = _pooled_pearson(real, lag)
        g, g_early, g_late = _pooled_pearson(gen, lag)
        by_lag[lag] = float(np.abs(r - g)[offdiag].mean())
        constants[lag] = {
            "real_early": np.flatnonzero(r_early).tolist(),
            "real_late": np.flatnonzero(r_late).tolist(),
            "generated_early": np.flatnonzero(g_early).tolist(),
            "generated_late": np.flatnonzero(g_late).tolist(),
        }
    distance = float(np.mean(list(by_lag.values())))
    if diagnostics:
        return distance, by_lag, constants
    return distance


def _kernel_sum(left, right, gamma, block_size, *, within=False):
    total = 0.0
    for start in range(0, len(left), block_size):
        block = cdist(left[start:start + block_size], right, "sqeuclidean")
        block *= -gamma
        np.exp(block, out=block)
        if within:
            rows = np.arange(len(block))
            block[rows, start + rows] = 0.0
        total += block.sum()
    return total


def mmd_gamma(sigma):
    sigma = float(sigma)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        gamma = (0.5 / np.float64(sigma)) / sigma
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("MMD sigma and its RBF gamma must be finite and positive")
    return float(gamma)


def mmd2_rbf(real, gen, sigma, block_size=256):
    """Fixed-kernel, U-statistic-form MMD², including negative estimates."""
    real, gen = _metric_inputs(real, gen)
    gamma = mmd_gamma(sigma)
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("MMD block size must be a positive integer")
    x, y = real.reshape(len(real), -1), gen.reshape(len(gen), -1)
    n, m = len(x), len(y)
    xx = _kernel_sum(x, x, gamma, block_size, within=True) / (n * (n - 1))
    yy = _kernel_sum(y, y, gamma, block_size, within=True) / (m * (m - 1))
    xy = _kernel_sum(x, y, gamma, block_size) / (n * m)
    return float(xx + yy - 2.0 * xy)


def psd_distance(real, gen, *, diagnostics=False):
    """Mean absolute distance of averaged one-sided non-DC PSDs (BKL)."""
    real, gen = _metric_inputs(real, gen)
    length = real.shape[-1]
    if length < 2:
        raise ValueError("PSD requires window length >= 2")

    def mean_psd(data):
        total = np.zeros((data.shape[1], length // 2), dtype=np.float64)
        # Fixed implementation batch; not a statistical sampling step.
        for start in range(0, len(data), 256):
            freq, power = periodogram(
                data[start:start + 256],
                fs=1.0,
                window="boxcar",
                nfft=length,
                detrend="constant",
                return_onesided=True,
                scaling="density",
                axis=-1,
            )
            total += power[..., 1:].sum(axis=0, dtype=np.float64)
        return freq[1:], total / len(data)

    freq, real_psd = mean_psd(real)
    gen_freq, gen_psd = mean_psd(gen)
    if not np.array_equal(freq, gen_freq):
        raise ValueError("PSD frequency grids differ")
    if not np.isfinite(real_psd).all() or not np.isfinite(gen_psd).all():
        raise FloatingPointError("Nonfinite PSD values")

    error = np.abs(real_psd - gen_psd)
    distance = float(error.mean())
    if not np.isfinite(distance):
        raise FloatingPointError("Nonfinite PSD distance")
    if not diagnostics:
        return distance

    return distance, {
        "frequency": freq.tolist(),
        "frequency_unit": "cycles_per_sample",
        "real_mean_psd": real_psd.tolist(),
        "generated_mean_psd": gen_psd.tolist(),
        "abs_error_by_frequency": error.mean(axis=0).tolist(),
        "abs_error_by_variable": error.mean(axis=1).tolist(),
    }
