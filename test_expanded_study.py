import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

from expanded_study import bootstrap_interval, evaluate


class ExpandedStudyTests(unittest.TestCase):
    def test_paired_bootstrap_resamples_query_differences(self):
        indices = np.array([[0, 0], [1, 1], [0, 1]])
        interval = bootstrap_interval(np.array([1.0, -1.0]), indices)
        np.testing.assert_allclose(interval, [-0.95, 0.95])

    @patch("expanded_study.search")
    @patch("expanded_study.collection", return_value=nullcontext("test"))
    @patch("expanded_study.lexical_rankings")
    def test_evaluate_records_paired_wins_ties_losses(self, lexical, _collection, search):
        data = {
            "docs": np.zeros((2, 1)), "vectors": np.zeros((2, 1)),
            "doc_ids": ["a", "b"], "query_ids": ["q1", "q2"],
            "qrels": {"q1": {"a": 1}, "q2": {"b": 1}},
        }
        search.return_value = ([[(1, 1), (0, 0)], [(1, 1), (0, 0)]], 0.1)
        lexical.return_value = [[(0, 1), (1, 0)], [(1, 1), (0, 0)]]
        rows, values, elapsed = evaluate(data)
        bm25 = next(row for row in rows if row["method"] == "bm25")
        self.assertEqual(bm25["wins_ties_losses_vs_dense"], [1, 1, 0])
        self.assertGreater(bm25["ndcg10_delta_vs_dense"], 0)
        self.assertEqual(len(values["dense"][0]), 2)
        self.assertEqual(elapsed, 0.1)


if __name__ == "__main__":
    unittest.main()
