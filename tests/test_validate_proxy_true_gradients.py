import unittest

from analysis.validate_proxy_true_gradients import (
    choose_stratified_samples,
    paired_metrics,
    thresholded_mean,
)


class ProxyTrueGradientValidationTest(unittest.TestCase):
    def test_stratified_selection_is_balanced_and_deterministic(self):
        rows = []
        for selected in (True, False):
            for index in range(40):
                rows.append(
                    {
                        "sample_id": (1000 if selected else 2000) + index,
                        "sample_score": float(index),
                        "selected_sample": selected,
                    }
                )
        first = choose_stratified_samples(rows, num_traces=16, seed=2027)
        second = choose_stratified_samples(rows, num_traces=16, seed=2027)
        self.assertEqual(first, second)
        self.assertEqual(sum(row["stratum_selected"] for row in first), 8)
        self.assertEqual(
            {row["stratum_quartile"] for row in first}, {0, 1, 2, 3}
        )

    def test_pair_metrics(self):
        rows = [
            {
                "sample_id": 1,
                "proxy_utility": float(value),
                "true_utility": float(value * 2),
            }
            for value in range(-5, 5)
        ]
        metrics = paired_metrics(rows)
        self.assertAlmostEqual(metrics["spearman"], 1.0)
        self.assertAlmostEqual(metrics["kendall_tau_b"], 1.0)
        self.assertAlmostEqual(metrics["sign_agreement"], 1.0)
        self.assertAlmostEqual(metrics["top20_jaccard"], 1.0)

    def test_thresholded_trace_mean_and_fixed_support(self):
        rows = [
            {"proxy": -2.0, "true": 5.0},
            {"proxy": 1.0, "true": -4.0},
            {"proxy": 3.0, "true": 2.0},
        ]
        self.assertAlmostEqual(thresholded_mean(rows, "proxy"), 2.0)
        self.assertAlmostEqual(thresholded_mean(rows, "true"), 3.5)
        self.assertAlmostEqual(
            thresholded_mean(rows, "true", support_key="proxy"),
            -1.0,
        )


if __name__ == "__main__":
    unittest.main()
