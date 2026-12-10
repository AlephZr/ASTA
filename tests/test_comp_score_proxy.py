import unittest

import torch

from comp_score_proxy import compute_proxy_scores


class ProxyScoreTest(unittest.TestCase):
    def test_compute_proxy_scores_preserves_existing_inner_product(self):
        records = [
            {"sample_id": 0, "step_id": 0, "step_name": "step_1", "vector_idx": 0},
            {"sample_id": 0, "step_id": 1, "step_name": "step_2", "vector_idx": 1},
            {"sample_id": 0, "step_id": 2, "step_name": "answer", "vector_idx": 2},
        ]
        vectors = torch.tensor(
            [
                [2.0, 0.0],
                [4.0, 0.0],
                [8.0, 0.0],
            ]
        )

        hist_scores, final_scores = compute_proxy_scores(
            records,
            vectors,
            history_agg="cumulative_mean",
            history_window=4,
            history_ema_alpha=0.9,
            final_step_choice="answer",
            score_answer_final=False,
        )

        self.assertTrue(torch.isclose(hist_scores[1], torch.tensor(8.0)))
        self.assertTrue(torch.isclose(final_scores[0], torch.tensor(16.0)))


if __name__ == "__main__":
    unittest.main()
