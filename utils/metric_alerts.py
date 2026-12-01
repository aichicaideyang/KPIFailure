"""Causal alarm scoring for aligned metric and forecast-residual streams."""

import numpy as np


def trailing_minimum(scores, buckets):
    """Confirm a threshold crossing at the last bucket of a sustained run."""
    if buckets < 1:
        raise ValueError("buckets must be positive")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError("scores must be a one-dimensional sequence")
    if not scores.size or buckets == 1:
        return scores.copy()
    minimum = scores.copy()
    for lag in range(1, min(buckets, scores.size)):
        np.minimum(minimum[lag:], scores[:-lag], out=minimum[lag:])
    minimum[:buckets - 1] = -np.inf
    return minimum


def corroborated_score(metric_score, residual_score, weight=.5, saturation=2.):
    """Increase metric evidence by a bounded amount when residuals agree."""
    metric_score = np.asarray(metric_score, dtype=float)
    residual_score = np.asarray(residual_score, dtype=float)
    if metric_score.ndim != 1 or metric_score.shape != residual_score.shape:
        raise ValueError("metric and residual scores must be aligned one-dimensional streams")
    if not 0 <= weight <= 1 or saturation <= 0:
        raise ValueError("weight must be in [0, 1] and saturation must be positive")
    metric_score = np.maximum(np.where(np.isfinite(metric_score), metric_score, 0.), 0.)
    residual = np.maximum(np.where(np.isfinite(residual_score), residual_score, 0.), 0.)
    return metric_score * (1. + weight * (residual / (residual + saturation)))


def alarm_times(times, scores, *, start, threshold, cooldown_seconds, confirmation_buckets=1):
    """Emit the timestamp of each eligible, confirmed threshold crossing."""
    times = np.asarray(times)
    scores = np.asarray(scores, dtype=float)
    if times.ndim != 1 or times.shape != scores.shape:
        raise ValueError("times and scores must be aligned one-dimensional streams")
    if not 0 <= start <= times.size or cooldown_seconds < 0:
        raise ValueError("invalid detection start or cooldown")
    if not np.isfinite(threshold) or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError("threshold must be finite and times must be increasing")
    confirmed = trailing_minimum(
        np.where(np.isfinite(scores[start:]), scores[start:], -np.inf), confirmation_buckets
    ) >= threshold
    edges = np.flatnonzero(confirmed & ~np.r_[False, confirmed[:-1]]) if confirmed.size else []
    alarms = []
    for index in edges:
        timestamp = int(times[start + index])
        if not alarms or timestamp - alarms[-1] >= cooldown_seconds:
            alarms.append(timestamp)
    return alarms
