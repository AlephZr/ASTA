import unittest
from pathlib import Path

from analysis.summarize_revision_eval import extract_metrics, relative_aggregates


class SummarizeRevisionEvalTest(unittest.TestCase):
    def test_extracts_hallusion_overall_as_component_mean(self):
        path = Path("model_HallusionBench_score.csv")
        rows = [
            {
                "split": "Overall",
                "aAcc": "62.9863301787592",
                "fAcc": "39.3063583815028",
                "qAcc": "38.0219780219780",
            }
        ]
        self.assertAlmostEqual(
            extract_metrics(path, rows)["Hallusion"],
            46.7715555274133,
        )

    def test_extracts_mmt_fraction_as_percent(self):
        path = Path("model_MMT-Bench_VAL_acc.csv")
        rows = [{"split": "VAL", "Overall": "0.572"}]
        self.assertAlmostEqual(extract_metrics(path, rows)["MMT"], 57.2)

    def test_extracts_mathvision_overall(self):
        path = Path("model_MathVision_MINI_judge_score.csv")
        rows = [
            {"Subject": "Overall", "acc": "18.42"},
            {"Subject": "algebra", "acc": "15.0"},
        ]
        self.assertEqual(
            extract_metrics(path, rows),
            {"MathVision-MINI": 18.42},
        )

    def test_relative_aggregates_match_identical_reference(self):
        metrics = {
            "Hallusion": 43.7,
            "SQA": 80.2,
            "MMBench": 69.3,
            "MME-P": 1517.3,
            "MME-C": 656.1,
            "MMT": 55.0,
            "MMT-MI": 53.4,
            "MathVista": 52.5,
            "MathVision-MINI": 16.4,
            "MathVision": 14.7,
        }
        self.assertEqual(
            relative_aggregates(metrics, metrics),
            {"Broad Avg.": 100.0, "Math Avg.": 100.0, "Joint": 100.0},
        )


if __name__ == "__main__":
    unittest.main()
