# Hybrid retrieval: dense, BM25, and rank fusion

An independent, reproducible study of document retrieval quality. It compares exact
dense search in a **real Qdrant server** with lexical BM25 and reciprocal rank
fusion (RRF) implemented in Python. This is not a benchmark of Qdrant's native
hybrid API, approximate search, or serving throughput.

## Research question and design

Does fusion improve document-level retrieval over its constituent rankings, and
how sensitive is it to the RRF constant and candidate depth? We evaluate the
judged test queries of two public BEIR datasets, SciFact and NFCorpus, using the
same fixed configuration for both:

* Dense: exact cosine top 100 in Qdrant, with
  `sentence-transformers/all-MiniLM-L6-v2` revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Documents are title plus text;
  document and query inputs are truncated to 256 tokens, attention-mask mean
  pooled, and L2-normalized.
* Lexical: BM25 (`k1=1.2`, `b=0.75`) over lowercase word tokens including
  single-character tokens, implemented with scikit-learn counts and SciPy.
  Query term frequencies are retained. Only positive-score candidates are used;
  ties are resolved by corpus order.
* Fusion: sum `1/(k + rank)` over the input lists, breaking ties by document
  index. The primary configuration uses `k=60`, depth 100 per input. The
  fixed sensitivity comparisons use `k=10`, `k=120` (depth 100) and depth 20
  (`k=60`). These are sensitivity analyses, not a held-out hyperparameter search.
* Evaluate nDCG@10 with gains `2^grade - 1` and Recall@10 against the same
  positive qrels. Queries with no positive test qrels are excluded. Unjudged
  documents count as nonrelevant. When fewer than ten results are returned,
  the ideal ranking still uses up to ten relevant documents.
* Uncertainty is the 2.5th–97.5th percentile of 2,000 query-level bootstrap
  resamples (seed 2026), including paired differences against dense. This
  describes query-sampling uncertainty within each fixed dataset; it is not
  uncertainty over models, datasets, or relevance judgments.

Qdrant v1.21.0 used `m=16`, `ef_construct=100`, indexing threshold 1 KB and
full-scan threshold 10 KB; these are **not default-planner settings**. Indexing
completed before exact queries. These graph-index settings do not turn the
reported exact dense search into an ANN benchmark.

## Expanded results

The study used all 300 judged SciFact queries over 5,183 documents and all 323
judged NFCorpus queries over 3,633 documents.

| Dataset | Method | nDCG@10 | Recall@10 | nDCG@10 difference vs dense (95% paired CI) |
|---|---|---:|---:|---:|
| SciFact | Dense | 0.645 | 0.783 | — |
| SciFact | BM25 | 0.663 | 0.788 | +0.018 [−0.019, +0.056] |
| SciFact | RRF k=60, depth=100 | 0.680 | 0.814 | +0.035 [+0.006, +0.063] |
| SciFact | RRF k=10, depth=100 | 0.698 | 0.843 | +0.053 [+0.026, +0.079] |
| SciFact | RRF k=120, depth=100 | 0.678 | 0.807 | +0.033 [+0.004, +0.060] |
| SciFact | RRF k=60, depth=20 | 0.691 | 0.839 | +0.046 [+0.022, +0.071] |
| NFCorpus | Dense | 0.317 | 0.155 | — |
| NFCorpus | BM25 | 0.307 | 0.149 | −0.010 [−0.032, +0.014] |
| NFCorpus | RRF k=60, depth=100 | 0.344 | 0.169 | +0.027 [+0.010, +0.043] |
| NFCorpus | RRF k=10, depth=100 | 0.347 | 0.173 | +0.030 [+0.015, +0.046] |
| NFCorpus | RRF k=120, depth=100 | 0.343 | 0.169 | +0.026 [+0.010, +0.043] |
| NFCorpus | RRF k=60, depth=20 | 0.344 | 0.173 | +0.026 [+0.012, +0.042] |

Primary RRF improved mean nDCG@10 over dense on both datasets, but individual
queries also worsened: wins/ties/losses were 82/182/36 for SciFact and
126/122/75 for NFCorpus. Differences across RRF settings are descriptive, not
held-out selection. NFCorpus Recall@10 is much lower; dataset differences and
the ten-document cutoff limit direct cross-dataset comparisons.

![Mean nDCG and paired differences with bootstrap intervals](results/expanded/figure.png)

[Full results and environment](results/expanded/summary.json) ·
[SciFact per-query scores](results/expanded/scifact_per_query.csv) ·
[NFCorpus per-query scores](results/expanded/nfcorpus_per_query.csv)

## Pilot

The original SciFact pilot is preserved in
[`results/summary.json`](results/summary.json) and
[`results/figure.png`](results/figure.png). It reported nDCG@10 of 0.645
(dense), 0.663 (BM25), and 0.680 (RRF). The pilot was descriptive and used the
earlier metric implementation, which normalized short result lists by a
shortened ideal ranking. The expanded evaluation fixes this edge case.

## Limitations

Only two biomedical/scientific datasets, one encoder, one qrels split and one
lexical tokenizer are studied. Judgments can be incomplete and query
difficulty varies; results should not be generalized to arbitrary corpora.
Bootstrap intervals assume queries are exchangeable and do not correct for
multiple comparisons. Neither significance nor causality follows from these
descriptive comparisons. RRF and BM25 run outside Qdrant; neither latency nor
native hybrid search performance is measured. The stored dense batch time
includes network and serialization and is not a latency percentile. The shared
host can add noise. No generated answers, rerankers, ANN recall, quantization,
or production traffic are evaluated. Dataset and model licenses apply separately.

## Reproduce

Requires Python 3.12, Docker, `flock`, `taskset`, curl, and the dependencies in
`requirements.txt`. Model weights, data and the server image are not included.
The experiment uses the local caches; prepare them beforehand using their
official sources. To reproduce from scratch, after installing dependencies:

```bash
python -m unittest -v
python download_data.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python prepare.py --dataset scifact --output data/scifact.npz --threads 3
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python prepare.py --dataset nfcorpus --output data/nfcorpus.npz --threads 3
```

`download_data.py` verifies pinned archive SHA-256 values; offline preparation
requires the pinned model revision to be cached first. `load_data` verifies
archives, embedding metadata, dimensions, normalization, and ID order. Existing
output files are not overwritten. The study also records each `.npz` SHA-256,
package versions, and Qdrant version; byte-identical NPZ files are not expected
across different serialization runs.

With `qdrant/qdrant:v1.21.0` already available locally, run:

```bash
# Point RESEARCH_LOCK to the shared lock when multiple studies share a host.
PYTHON=python RESEARCH_LOCK="$PWD/.research-compute.lock" ./run_expanded.sh results-reproduced
python verify_results.py results-reproduced
```

The runner waits up to two hours for the lock, starts its own uniquely named
container on a dynamically assigned loopback port, limits it and the client to
three CPUs, waits for readiness, and stops only that container on exit. It
does not pull images or touch other containers. Never direct the scripts at a
shared or production Qdrant server. A failed run may leave partial output;
inspect or remove the chosen output directory before retrying.
The verifier checks aggregation and bootstrap intervals against the per-query
CSV and checks data fingerprints; it does not independently reconstruct
rankings or verify the source relevance judgments.

## References

* [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663).
* [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114).
* [SciFact](https://huggingface.co/datasets/BeIR/scifact) and [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus).
