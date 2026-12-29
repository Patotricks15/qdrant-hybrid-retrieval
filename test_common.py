import unittest

import numpy as np

from common import metrics, overlap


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


if __name__ == "__main__":
    unittest.main()
