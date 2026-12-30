"""Reproduce the two-dataset, fixed-configuration hybrid retrieval study."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests

from common import BASE, DATA, SEED, collection, load_data, metrics, search
from study import lexical_rankings, rrf

METHODS = ("dense", "bm25", "rrf60", "rrf10", "rrf120", "rrf60_depth20")
BOOTSTRAPS = 2000


def bootstrap_interval(values, indices):
    means = values[indices].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def evaluate(data):
    lexical = lexical_rankings(data)
    with collection(data["docs"]) as name:
        dense, elapsed = search(name, data["vectors"], limit=100, exact=True)
    rankings = {
        "dense": dense,
        "bm25": lexical,
        "rrf60": [rrf(pair, k=60) for pair in zip(dense, lexical, strict=True)],
        "rrf10": [rrf(pair, k=10) for pair in zip(dense, lexical, strict=True)],
        "rrf120": [rrf(pair, k=120) for pair in zip(dense, lexical, strict=True)],
        "rrf60_depth20": [rrf(pair, k=60, depth=20) for pair in zip(dense, lexical, strict=True)],
    }
    values = {method: metrics(rankings[method], data) for method in METHODS}
    indices = np.random.default_rng(SEED).integers(
        0, len(dense), size=(BOOTSTRAPS, len(dense)))
    rows = []
    for method in METHODS:
        ndcg, recall = values[method]
        delta = ndcg - values["dense"][0]
        rows.append({
            "method": method,
            "ndcg10": float(ndcg.mean()),
            "ndcg10_ci95": bootstrap_interval(ndcg, indices),
            "recall10": float(recall.mean()),
            "recall10_ci95": bootstrap_interval(recall, indices),
            "ndcg10_delta_vs_dense": float(delta.mean()),
            "ndcg10_delta_ci95": bootstrap_interval(delta, indices),
            "wins_ties_losses_vs_dense": [
                int(np.count_nonzero(delta > 1e-12)),
                int(np.count_nonzero(np.abs(delta) <= 1e-12)),
                int(np.count_nonzero(delta < -1e-12)),
            ],
        })
    return rows, values, elapsed


def plot(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    labels = ["Dense", "BM25", "RRF k=60", "RRF k=10", "RRF k=120", "RRF depth=20"]
    colors = ["#326da8", "#db9148"]
    y = np.arange(len(METHODS))
    for dataset_index, result in enumerate(results):
        offset = (dataset_index - 0.5) * 0.22
        rows = result["rows"]
        for ax, key, ci_key in [
            (axes[0], "ndcg10", "ndcg10_ci95"),
            (axes[1], "ndcg10_delta_vs_dense", "ndcg10_delta_ci95"),
        ]:
            means = np.array([r[key] for r in rows])
            intervals = np.array([r[ci_key] for r in rows])
            ax.hlines(y + offset, intervals[:, 0], intervals[:, 1], color=colors[dataset_index])
            ax.plot(means, y + offset, "o", color=colors[dataset_index], label=result["dataset"])
    axes[0].set(xlabel="Mean nDCG@10 (95% bootstrap CI)", yticks=y, yticklabels=labels)
    axes[1].set(xlabel="Paired nDCG@10 difference vs dense (95% CI)")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    version = requests.get(BASE + "/", timeout=10)
    version.raise_for_status()
    results = []
    for name in ("scifact", "nfcorpus"):
        data = load_data(name)
        rows, values, elapsed = evaluate(data)
        with (args.output / f"{name}_per_query.csv").open("x", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["query_id", "method", "ndcg10", "recall10"])
            for i, query_id in enumerate(data["query_ids"]):
                for method in METHODS:
                    writer.writerow([query_id, method, values[method][0][i], values[method][1][i]])
        result = {
            "dataset": name, "documents": len(data["doc_ids"]), "queries": len(data["query_ids"]),
            "embedding_metadata": data["metadata"],
            "embedding_file_sha256": hashlib.sha256((DATA / f"{name}.npz").read_bytes()).hexdigest(),
            "dense_batch_seconds": elapsed, "rows": rows,
        }
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    summary = {
        "description": "Exact Qdrant dense search, Python BM25 and Python RRF; document-level metrics at 10",
        "bootstrap": {"seed": SEED, "resamples": BOOTSTRAPS, "method": "paired query percentile"},
        "server": version.json(), "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "matplotlib", "requests")},
        "datasets": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot(results, args.output / "figure.png")


if __name__ == "__main__":
    main()
