"""Shared data validation, isolated Qdrant operations and retrieval metrics."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import requests

BASE = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
DATA = Path(__file__).parent / "data"
SEED = 2026
ARCHIVES = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
}


def api(method: str, path: str, **kwargs):
    response = requests.request(method, BASE + path, timeout=180, **kwargs)
    if not response.ok:
        raise RuntimeError(f"Qdrant HTTP {response.status_code}: {response.text[:2000]}")
    result = response.json()
    if result.get("status") != "ok":
        raise RuntimeError(f"Qdrant error: {result}")
    return result["result"]


def load_data(name: str = "scifact") -> dict:
    archive = DATA / f"{name}.zip"
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != ARCHIVES[name]:
        raise ValueError(f"{name}: source archive checksum mismatch")
    with zipfile.ZipFile(archive) as source:
        def lines(filename):
            with source.open(f"{name}/{filename}") as handle:
                return [json.loads(line) for line in handle]
        corpus, all_queries = lines("corpus.jsonl"), lines("queries.jsonl")
        with source.open(f"{name}/qrels/test.tsv") as handle:
            qrels: dict[str, dict[str, int]] = {}
            for row in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"), delimiter="\t"):
                grade = int(row["score"])
                if grade > 0:
                    qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = grade
    queries = [row for row in all_queries if row["_id"] in qrels]
    with np.load(DATA / f"{name}.npz", allow_pickle=False) as source:
        docs, query_vectors = source["docs"].copy(), source["queries"].copy()
        doc_ids, query_ids = source["doc_ids"].tolist(), source["query_ids"].tolist()
        metadata = json.loads(str(source["metadata"]))
    if metadata["archive_sha256"] != digest or metadata["dataset"] != name:
        raise ValueError("Embeddings do not match archive")
    if (metadata.get("model") != "sentence-transformers/all-MiniLM-L6-v2"
            or metadata.get("revision") != "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
            or metadata.get("max_length") != 256
            or metadata.get("pooling") != "attention-mask mean, L2 normalized"):
        raise ValueError("Embeddings do not match the recorded model configuration")
    if doc_ids != [r["_id"] for r in corpus] or query_ids != [r["_id"] for r in queries]:
        raise ValueError("Archive and embedding ordering mismatch")
    if (docs.ndim != 2 or query_vectors.ndim != 2 or docs.shape != (len(doc_ids), 384)
            or query_vectors.shape != (len(query_ids), 384)
            or not np.isfinite(docs).all() or not np.isfinite(query_vectors).all()
            or not np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
            or not np.allclose(np.linalg.norm(query_vectors, axis=1), 1.0, atol=1e-4)):
        raise ValueError("Embeddings must be finite unit vectors with matching dimensions")
    return dict(name=name, docs=docs, vectors=query_vectors, corpus=corpus, queries=queries,
                doc_ids=doc_ids, query_ids=query_ids, qrels=qrels, metadata=metadata)


@contextmanager
def collection(docs: np.ndarray, *, payloads=None, distance="Cosine", hnsw=None, quantization=None,
               payload_index=None):
    name = "research_" + uuid.uuid4().hex
    config = {"vectors": {"size": int(docs.shape[1]), "distance": distance},
              "optimizers_config": {"indexing_threshold": 1},
              "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10, **(hnsw or {})}}
    if quantization:
        config["quantization_config"] = quantization
    api("PUT", f"/collections/{name}", json=config)
    try:
        if payload_index:
            api("PUT", f"/collections/{name}/index?wait=true", json=payload_index)
        if payloads is None:
            payloads = [{} for _ in docs]
        if len(payloads) != len(docs):
            raise ValueError("Payload and vector counts do not match")
        for offset in range(0, len(docs), 256):
            points = [{"id": i, "vector": docs[i].tolist(), "payload": payloads[i]}
                      for i in range(offset, min(offset + 256, len(docs)))]
            api("PUT", f"/collections/{name}/points?wait=true", json={"points": points})
        wait_indexed(name, len(docs))
        yield name
    finally:
        api("DELETE", f"/collections/{name}")


def wait_indexed(name: str, count: int, timeout: int = 180):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        state = api("GET", f"/collections/{name}")
        if state["status"] == "green" and state["points_count"] == count and state["indexed_vectors_count"] >= count:
            return state
        time.sleep(0.5)
    raise TimeoutError(f"Qdrant index did not finish: {state}")


def search(name: str, vectors: np.ndarray, *, limit=10, exact=False, ef=64, query_filter=None, quant=None):
    requests_ = []
    for vector in vectors:
        params = {"exact": exact, "hnsw_ef": ef}
        if quant is not None:
            params["quantization"] = quant
        row = {"query": vector.tolist(), "limit": limit, "params": params}
        if query_filter is not None:
            row["filter"] = query_filter
        requests_.append(row)
    results = []
    start = time.perf_counter()
    for offset in range(0, len(requests_), 25):
        response = api("POST", f"/collections/{name}/points/query/batch",
                       json={"searches": requests_[offset:offset + 25]})
        results.extend(response)
    elapsed = time.perf_counter() - start
    return [[(int(p["id"]), float(p["score"])) for p in row["points"]] for row in results], elapsed


def metrics(rankings, dataset: dict, query_indices=None, *, cutoff=10):
    if query_indices is None:
        query_indices = range(len(dataset["query_ids"]))
    ndcgs, recalls = [], []
    for ranking, qi in zip(rankings, query_indices, strict=True):
        labels = dataset["qrels"][dataset["query_ids"][qi]]
        ranking = ranking[:cutoff]
        grades = np.asarray([labels.get(dataset["doc_ids"][idx], 0) for idx, _ in ranking])
        ideal = np.asarray(sorted(labels.values(), reverse=True)[:cutoff])
        discount = 1 / np.log2(np.arange(len(ranking)) + 2)
        numerator = np.sum((2 ** grades - 1) * discount)
        ideal_discount = 1 / np.log2(np.arange(len(ideal)) + 2)
        denominator = np.sum((2 ** ideal - 1) * ideal_discount)
        ndcgs.append(float(numerator / denominator) if denominator else 0.0)
        recalls.append(float(np.count_nonzero(grades) / len(labels)))
    return np.asarray(ndcgs), np.asarray(recalls)


def overlap(rankings, reference):
    return np.asarray([len({idx for idx, _ in found} & {idx for idx, _ in exact}) / len(exact)
                       for found, exact in zip(rankings, reference, strict=True)])


def write_result(path: Path, result: dict, draw):
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    draw(path / "figure.png")
