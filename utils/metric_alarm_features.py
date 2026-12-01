"""Build metric and forecast-residual features for a supervised alarm calibrator."""

from typing import NamedTuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .metric_alerts import corroborated_score


class AlarmFeatures(NamedTuple):
    metric: np.ndarray
    with_residual: np.ndarray
    persistent_metric_score: np.ndarray
    residual_score: np.ndarray
    corroborated_metric_score: np.ndarray


def _past_mean(values, width):
    padded = np.pad(values, ((width - 1, 0), (0, 0)), mode="edge")
    sums = np.concatenate([np.zeros((1, values.shape[1])), np.cumsum(padded, axis=0)])
    return (sums[width:] - sums[:-width]) / width


def _log_deviation(values, start, stop):
    reference = values[start:stop]
    median = np.median(reference)
    spread = max(
        1.4826 * np.median(np.abs(reference - median)),
        (np.quantile(reference, .75) - np.quantile(reference, .25)) / 1.349,
        .35,
    )
    return np.log1p(np.maximum((values - median) / spread, 0.))


def _energy(values):
    absolute = np.abs(values)
    return np.percentile(absolute, 95, axis=1) + .25 * absolute.max(axis=1)


def build_alarm_features(
    standardized_metrics, baro_scores, residual_energy, *, prefix_buckets, residual_context
):
    """Use a fixed baseline prefix and trailing windows on aligned, finite streams."""
    scaled = np.asarray(standardized_metrics)
    baro = np.asarray(baro_scores)
    energy = np.asarray(residual_energy)
    if scaled.ndim != 2 or scaled.shape[1] == 0:
        raise ValueError("standardized_metrics must have shape (buckets, channels)")
    if baro.shape != (len(scaled),) or energy.shape != baro.shape:
        raise ValueError("BARO scores and residual energies must align with metric buckets")
    if not 0 <= residual_context < prefix_buckets - 2 or prefix_buckets > len(scaled):
        raise ValueError("at least three baseline residual buckets are required")
    if not all(np.isfinite(values).all() for values in (scaled, baro, energy)):
        raise ValueError("metric and residual inputs must be finite")

    residual = _log_deviation(energy, residual_context, prefix_buckets)
    smoothed = _past_mean(scaled, 3)
    earlier = _past_mean(scaled, 6)[np.maximum(0, np.arange(len(scaled)) - 3)]
    level = _log_deviation(_energy(smoothed), 2, prefix_buckets)
    change = _log_deviation(_energy(smoothed - earlier), 2, prefix_buckets)
    instantaneous = _log_deviation(_energy(scaled), 0, prefix_buckets)
    statistical = .65 * level + .35 * change
    corroborated = corroborated_score(statistical, residual)
    metric = np.column_stack([
        np.log1p(np.maximum(baro, 0.)), level, change, instantaneous,
        _past_mean(level[:, None], 5)[:, 0], _past_mean(change[:, None], 3)[:, 0],
    ])
    with_residual = np.column_stack([
        metric, residual, _past_mean(residual[:, None], 3)[:, 0], corroborated,
    ])
    return AlarmFeatures(metric, with_residual, statistical, residual, corroborated)


def fit_alarm_calibrator(feature_cases, label_cases, *, seed=42):
    """Fit a classifier with equal total sample weight per training incident."""
    if len(feature_cases) != len(label_cases) or not len(feature_cases):
        raise ValueError("paired training cases are required")
    if any(len(features) != len(labels) or not len(labels)
           for features, labels in zip(feature_cases, label_cases)):
        raise ValueError("each training case needs a label for every feature row")
    weights = np.concatenate([np.full(len(labels), 1. / len(labels)) for labels in label_cases])
    weights *= len(weights) / weights.sum()
    return HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=12, min_samples_leaf=35, l2_regularization=2.,
        random_state=seed,
    ).fit(np.concatenate(feature_cases), np.concatenate(label_cases), sample_weight=weights)
