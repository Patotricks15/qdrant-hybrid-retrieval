"""Check published aggregate statistics against the per-query measurements."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from common import DATA, SEED, load_data
from expanded_study import BOOTSTRAPS, METHODS, bootstrap_interval


def verify(directory):
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["bootstrap"]["seed"] == SEED
    assert summary["bootstrap"]["resamples"] == BOOTSTRAPS
    assert [r["dataset"] for r in summary["datasets"]] == ["scifact", "nfcorpus"]
    for result in summary["datasets"]:
        name = result["dataset"]
        data = load_data(name)
        assert result["documents"] == len(data["doc_ids"])
        assert result["queries"] == len(data["query_ids"])
        assert result["embedding_file_sha256"] == hashlib.sha256((DATA / f"{name}.npz").read_bytes()).hexdigest()
        assert result["embedding_metadata"] == data["metadata"]
        with (directory / f"{name}_per_query.csv").open(newline="") as handle:
            records = list(csv.DictReader(handle))
        assert len(records) == len(data["query_ids"]) * len(METHODS)
        values = {method: [] for method in METHODS}
        for i, record in enumerate(records):
            assert record["query_id"] == data["query_ids"][i // len(METHODS)]
            method = METHODS[i % len(METHODS)]
            assert record["method"] == method
            pair = [float(record["ndcg10"]), float(record["recall10"])]
            assert all(np.isfinite(v) and 0 <= v <= 1 + 1e-12 for v in pair)
            values[method].append(pair)
        values = {method: np.asarray(rows) for method, rows in values.items()}
        indices = np.random.default_rng(SEED).integers(
            0, len(data["query_ids"]), size=(BOOTSTRAPS, len(data["query_ids"])))
        assert [row["method"] for row in result["rows"]] == list(METHODS)
        for row in result["rows"]:
            value = values[row["method"]]
            delta = value[:, 0] - values["dense"][:, 0]
            np.testing.assert_allclose([row["ndcg10"], row["recall10"]], value.mean(axis=0))
            np.testing.assert_allclose(row["ndcg10_ci95"], bootstrap_interval(value[:, 0], indices))
            np.testing.assert_allclose(row["recall10_ci95"], bootstrap_interval(value[:, 1], indices))
            np.testing.assert_allclose(row["ndcg10_delta_vs_dense"], delta.mean())
            np.testing.assert_allclose(row["ndcg10_delta_ci95"], bootstrap_interval(delta, indices))
            assert row["wins_ties_losses_vs_dense"] == [
                int(np.count_nonzero(delta > 1e-12)),
                int(np.count_nonzero(np.abs(delta) <= 1e-12)),
                int(np.count_nonzero(delta < -1e-12)),
            ]
        print(f"{name}: verified {len(records)} per-query measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
