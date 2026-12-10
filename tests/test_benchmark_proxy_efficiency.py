import unittest

from analysis.benchmark_proxy_efficiency import (
    render_latex,
    summarize_measurements,
)


class ProxyEfficiencyBenchmarkTest(unittest.TestCase):
    def test_measurement_summary(self):
        rows = [
            {"seconds": 1.0, "incremental_peak_bytes": 100.0},
            {"seconds": 2.0, "incremental_peak_bytes": 200.0},
            {"seconds": 3.0, "incremental_peak_bytes": 150.0},
        ]
        summary = summarize_measurements(rows)
        self.assertEqual(summary["count"], 3)
        self.assertAlmostEqual(summary["mean_seconds"], 2.0)
        self.assertAlmostEqual(summary["median_seconds"], 2.0)
        self.assertEqual(summary["max_incremental_peak_bytes"], 200.0)

    def test_latex_discloses_protocol(self):
        method = {
            "total_seconds": 2.0,
            "mean_seconds": 1.0,
            "median_seconds": 1.0,
            "p90_seconds": 1.2,
            "traces_per_second": 1.0,
            "max_incremental_peak_bytes": 2**30,
            "mean_incremental_peak_bytes": 2**29,
            "count": 2,
            "sample_std_seconds": 0.1,
        }
        summary = {
            "num_measured_traces": 95,
            "warmup_traces": 5,
            "methods": {"proxy": method, "exact": {**method, "mean_seconds": 2.0}},
            "speedup_exact_over_proxy_mean": 2.0,
            "speedup_exact_over_proxy_median": 2.0,
        }
        latex = render_latex(summary)
        self.assertIn("conservative comparison", latex)
        self.assertIn("batch size one", latex)
        self.assertIn("2.00", latex)


if __name__ == "__main__":
    unittest.main()
