import unittest
from pathlib import Path

from analysis.rerun_vlmeval_review import (
    DATASETS,
    dataset_from_name,
    require_complete_predictions,
)


class RerunReviewTest(unittest.TestCase):
    def test_dataset_name_ignores_derived_files(self):
        self.assertEqual(
            dataset_from_name("model_MathVision.xlsx"),
            "MathVision",
        )
        self.assertIsNone(dataset_from_name("model_MathVision_score.csv"))
        self.assertIsNone(dataset_from_name("model_MME_auxmatch.xlsx"))

    def test_complete_predictions_are_required(self):
        candidates = {name: [Path(f"{name}.xlsx")] for name in DATASETS}
        require_complete_predictions("complete", candidates)

        candidates.pop("MathVision")
        with self.assertRaisesRegex(
            ValueError, "Incomplete raw predictions.*MathVision"
        ):
            require_complete_predictions("incomplete", candidates)


if __name__ == "__main__":
    unittest.main()
