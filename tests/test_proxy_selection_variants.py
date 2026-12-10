import unittest

from analysis.build_proxy_selection_variants import aggregate_scores, fuse_step_score


class SelectionVariantsTest(unittest.TestCase):
    def test_fusion_renormalizes_missing_history(self):
        self.assertAlmostEqual(fuse_step_score(float("nan"), 0.4, 0.7), 0.4)
        self.assertAlmostEqual(fuse_step_score(0.2, 0.4, 0.7), 0.34)

    def test_aggregations(self):
        values = [(1.0, 1), (2.0, 2), (8.0, 1), (9.0, 4)]
        self.assertAlmostEqual(aggregate_scores(values, "mean"), 5.0)
        self.assertAlmostEqual(aggregate_scores(values, "minimum"), 1.0)
        self.assertAlmostEqual(aggregate_scores(values, "bottom25_mean"), 1.0)
        self.assertAlmostEqual(aggregate_scores(values, "maximum"), 9.0)
        self.assertAlmostEqual(aggregate_scores(values, "token_weighted_mean"), 6.125)


if __name__ == "__main__":
    unittest.main()
