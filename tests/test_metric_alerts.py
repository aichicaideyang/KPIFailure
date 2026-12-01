import unittest

import numpy as np

from utils.metric_alarm_features import build_alarm_features
from utils.metric_alerts import alarm_times, corroborated_score


class MetricAlarmTest(unittest.TestCase):
    def test_confirmation_uses_past_buckets_and_respects_baseline(self):
        times = np.arange(0, 240, 30)
        scores = [5, 5, 0, 5, 5, 0, 5, 5]
        alarm_args = dict(start=1, threshold=3, cooldown_seconds=120, confirmation_buckets=2)
        self.assertEqual(alarm_times(times, scores, **alarm_args), [120])
        for end in range(1, len(times) + 1):
            self.assertEqual(
                alarm_times(times[:end], scores[:end], **alarm_args),
                [time for time in [120] if time <= times[end - 1]],
            )

    def test_residual_support_is_bounded(self):
        np.testing.assert_allclose(
            corroborated_score([0, 4, 4], [1000, 2, np.nan]), [0, 5, 4]
        )

    def test_alignment_and_increasing_times_are_required(self):
        with self.assertRaises(ValueError):
            corroborated_score([1, 2], [1])
        with self.assertRaises(ValueError):
            alarm_times([60, 30], [4, 4], start=0, threshold=3, cooldown_seconds=0)

    def test_features_after_the_baseline_do_not_use_future_values(self):
        metrics = np.arange(48, dtype=np.float32).reshape(16, 3)
        scores = np.arange(16, dtype=np.float32)
        full = build_alarm_features(metrics, scores, scores, prefix_buckets=8, residual_context=3)
        partial = build_alarm_features(
            metrics[:12], scores[:12], scores[:12], prefix_buckets=8, residual_context=3
        )
        np.testing.assert_allclose(full.metric[:12], partial.metric)
        np.testing.assert_allclose(full.with_residual[:12], partial.with_residual)


if __name__ == "__main__":
    unittest.main()
