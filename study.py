"""Independent Qdrant research pilot."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from common import collection, load_data, metrics, search, write_result


def plot_rows(rows, x, ys, output, xlabel):
    fig, axes = plt.subplots(1, len(ys), figsize=(5 * len(ys), 4), squeeze=False)
    for ax, (key, label) in zip(axes[0], ys, strict=True):
        ax.plot([row[x] for row in rows], [row[key] for row in rows], marker="o")
        ax.set(xlabel=xlabel, ylabel=label)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def lexical_rankings(data, limit=100):
    docs = [f'{r.get("title", "")} {r["text"]}' for r in data["corpus"]]
    queries = [r["text"] for r in data["queries"]]
    vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", binary=False)
    counts = vectorizer.fit_transform(docs).tocsr()
    q = vectorizer.transform(queries).tocsr()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
    k1, b = 1.2, 0.75
    weighted = counts.copy().astype(float)
    for i in range(len(docs)):
        start, end = weighted.indptr[i:i + 2]
        tf = weighted.data[start:end]
        weighted.data[start:end] = idf[weighted.indices[start:end]] * (tf * (k1 + 1)) / (
            tf + k1 * (1 - b + b * lengths[i] / lengths.mean()))
    lexical_scores = (q @ weighted.T).toarray()
    rankings = []
    for i in range(len(queries)):
        lexical = np.flatnonzero(lexical_scores[i] > 0)
        lexical = lexical[np.argsort(-lexical_scores[i, lexical], kind="stable")][:limit]
        rankings.append([(int(j), float(lexical_scores[i, j])) for j in lexical])
    return rankings


def rrf(rankings, *, k=60, depth=100):
    scores = {}
    for ranking in rankings:
        for position, (doc, _) in enumerate(ranking[:depth], start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def hybrid(data, output):
    lexical = lexical_rankings(data)
    with collection(data["docs"]) as name:
        dense, _ = search(name, data["vectors"], limit=100, exact=True)
    rows = []
    methods = {}
    for dense_row, lex_row in zip(dense, lexical, strict=True):
        fusion = rrf((dense_row, lex_row))
        for key, ranking in (("dense", dense_row), ("bm25", lex_row), ("rrf", fusion)):
            methods.setdefault(key, []).append(ranking[:10])
    for key, found in methods.items():
        ndcg, recall = metrics(found, data)
        rows.append({"method": key, "ndcg10": float(ndcg.mean()), "recall10": float(recall.mean())})
        print("hybrid", rows[-1], flush=True)
    def draw(path):
        plot_rows(rows, "method", (("ndcg10", "nDCG@10"), ("recall10", "Recall@10")), path, "Method")
    write_result(output, {"dataset": data["name"], "rows": rows, "fusion_k": 60}, draw)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("scifact", "nfcorpus"), default="scifact")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hybrid(load_data(args.dataset), args.output)
