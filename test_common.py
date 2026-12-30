import unittest

import numpy as np

from common import metrics, overlap
from study import lexical_rankings, rrf


class RetrievalMetricTests(unittest.TestCase):
    def test_metrics_use_document_ids_and_graded_labels(self):
        data = {"doc_ids": ["a", "b", "c"], "query_ids": ["q"],
                "qrels": {"q": {"b": 2, "c": 1}}}
        ndcg, recall = metrics([[(1, 0.9), (0, 0.5)]], data)
        expected = 3.0 / (3.0 + 1.0 / np.log2(3.0))
        self.assertAlmostEqual(ndcg[0], expected)
        self.assertAlmostEqual(recall[0], 0.5)

    def test_exact_neighbor_overlap(self):
        reference = [[(0, .9), (1, .8)]]
        found = [[(2, .9), (1, .8)]]
        self.assertAlmostEqual(overlap(found, reference)[0], .5)

    def test_short_result_uses_full_ideal_cutoff(self):
        data = {"doc_ids": ["a", "b"], "query_ids": ["q"],
                "qrels": {"q": {"a": 1, "b": 1}}}
        ndcg, recall = metrics([[(0, 1.0)]], data)
        self.assertAlmostEqual(ndcg[0], 1 / (1 + 1 / np.log2(3)))
        self.assertEqual(recall[0], .5)

    def test_empty_result(self):
        data = {"doc_ids": ["a"], "query_ids": ["q"], "qrels": {"q": {"a": 1}}}
        ndcg, recall = metrics([[]], data)
        self.assertEqual((ndcg[0], recall[0]), (0, 0))

    def test_metrics_enforce_cutoff(self):
        data = {"doc_ids": [str(i) for i in range(11)], "query_ids": ["q"],
                "qrels": {"q": {"10": 1}}}
        ndcg, recall = metrics([[(i, 1) for i in range(11)]], data)
        self.assertEqual((ndcg[0], recall[0]), (0, 0))

    def test_rrf_depth_and_tie_break(self):
        a = [(2, 1), (1, .5)]
        b = [(1, 1), (3, .5)]
        self.assertEqual([x[0] for x in rrf([a, b], k=60, depth=1)], [1, 2])
        fused = rrf([a, b], k=60, depth=2)
        self.assertEqual([x[0] for x in fused], [1, 2, 3])
        self.assertAlmostEqual(fused[0][1], 1 / 61 + 1 / 62)

    def test_lexical_ignores_zero_scores_and_resolves_ties_by_index(self):
        data = {"corpus": [{"text": "cat"}, {"text": "cat"}, {"text": "dog"}],
                "queries": [{"text": "cat"}, {"text": "bird"}]}
        results = lexical_rankings(data)
        self.assertEqual([idx for idx, _ in results[0]], [0, 1])
        self.assertEqual(results[1], [])


if __name__ == "__main__":
    unittest.main()
