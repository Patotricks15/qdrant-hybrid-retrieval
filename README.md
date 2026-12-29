# Hybrid Retrieval: Dense Search, BM25 and Rank Fusion

An independent research pilot using public data and an actual local Qdrant server. This is an exploratory evaluation, not a production benchmark.

## Research question

When does combining semantic and lexical rankings help retrieval?

## Method

Use exact dense top-100 search in Qdrant, and compute BM25 on the same corpus outside Qdrant using a local sparse matrix (k1=1.2, b=0.75). Fuse their top-100 lists in Python with reciprocal rank fusion, k=60. Evaluate document-level nDCG@10 and Recall@10 against the same qrels.

Dataset: [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact), 5,183 documents and 300 judged test queries unless a subset is stated above. Embeddings use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, mean pooling and L2 normalization. Document encoding truncates at 256 tokens. Test qrels provide graded relevance; nDCG and recall are measured at document level. Qdrant v1.21.0 used m=16 and ef_construct=100 unless varied. All indexing was complete before evaluation. The indexing threshold was 1 KB and the full-scan threshold was 10 KB, so these are not default-planner settings.

## Results

dense: nDCG@10 **0.645**, Recall@10 0.783 | bm25: nDCG@10 **0.663**, Recall@10 0.788 | rrf: nDCG@10 **0.680**, Recall@10 0.814.

![Study results](results/figure.png)

[Full measured results](results/summary.json)

## Limitations

The lexical index and rank fusion are computed in Python, not by Qdrant's native hybrid API; this is a retrieval-quality comparison, not a native hybrid performance benchmark. A single dataset and embedding model do not establish generalization; there is no downstream answer generation.

All reported latency values are one batch wall-clock measurement divided by the number of queries, including network/serialization overhead, not per-query latency percentiles. The shared host may introduce noise. There are no confidence intervals. Public data and model weights have their own licenses and are not included here.

## Reproduce

Python 3.12 and CPU were used. Download and hash-check the public BEIR files, then create embeddings using the pinned model revision:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python download_data.py
python prepare.py --dataset scifact --output data/scifact.npz --threads 3
```

In another terminal, launch the pinned server bound to localhost. The container is temporary; the experiment creates and deletes only its own randomly named collections:

```bash
docker run --rm --name qdrant-research --cpus=3 --memory=4g \
  -e QDRANT__TELEMETRY_DISABLED=true -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.21.0
```

Then run the study. It refuses to overwrite a nonempty output directory:

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 python study.py --output reproduced-results
```

For quantization, optionally set `QDRANT_CONTAINER=qdrant-research` to measure collection-directory allocated disk bytes using `docker exec` and `du -sB1`; otherwise disk size is reported as null. Use `QDRANT_URL` only to explicitly select another Qdrant endpoint. Never point experiments at a shared or production server.

## References

- [Cormack et al., Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114).
- [Thakur et al., BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663).
