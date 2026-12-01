mcp for kpi

### Metric alarm fusion

`detect_metric_alarms` accepts aligned metric anomaly scores and forecast residual
scores, for example from a BARO-like detector and a TameR forecaster. Set the
threshold on validation incidents. Confirmation uses consecutive buckets and
emits the timestamp at which the crossing is confirmed.

~~~json
{
  "times": [0, 30, 60, 90, 120],
  "metric_scores": [0.1, 0.2, 2.9, 3.1, 0.2],
  "residual_scores": [0.0, 0.5, 2.0, 2.1, 0.0],
  "baseline_buckets": 2,
  "confirmation_buckets": 2,
  "cooldown_seconds": 300,
  "threshold": 3.0
}
~~~

For the supervised variant, `utils.metric_alarm_features.build_alarm_features`
produces metric-only and metric-plus-residual feature matrices using a baseline
prefix and trailing windows. `fit_alarm_calibrator` takes one feature matrix and
binary label array per training incident. Use separate incidents to select an
alarm threshold and decode the calibrated probabilities with
`utils.metric_alerts.alarm_times`.
