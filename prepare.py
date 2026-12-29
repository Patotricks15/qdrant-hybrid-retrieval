"""Encode public BEIR test collections with a pinned sentence-embedding model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def read_beir(archive: Path, dataset: str) -> tuple[list[dict], list[dict], dict[str, dict[str, int]]]:
    with zipfile.ZipFile(archive) as source:
        def jsonlines(name: str) -> list[dict]:
            with source.open(f"{dataset}/{name}") as handle:
                return [json.loads(line) for line in handle]

        corpus, queries = jsonlines("corpus.jsonl"), jsonlines("queries.jsonl")
        with source.open(f"{dataset}/qrels/test.tsv") as handle:
            reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"), delimiter="\t")
            qrels: dict[str, dict[str, int]] = {}
            for row in reader:
                score = int(row["score"])
                if score > 0:
                    qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = score
    corpus_ids = {row["_id"] for row in corpus}
    queries = [row for row in queries if row["_id"] in qrels]
    if not corpus or not queries or len(corpus_ids) != len(corpus):
        raise ValueError(f"{dataset}: empty data or duplicate corpus IDs")
    if {row["_id"] for row in queries} != set(qrels):
        raise ValueError(f"{dataset}: qrels reference missing queries")
    if any(doc not in corpus_ids for rels in qrels.values() for doc in rels):
        raise ValueError(f"{dataset}: qrels reference missing corpus documents")
    return corpus, queries, qrels


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain zero-length or non-finite vectors")
    return vectors / norms


def encode(texts: list[str], model, tokenizer, batch_size: int, max_length: int) -> np.ndarray:
    import torch

    outputs = []
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            batch = tokenizer(
                [texts[index] for index in order[offset:offset + batch_size]], return_tensors="pt",
                padding=True, truncation=True, max_length=max_length,
            )
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            outputs.append(pooled.cpu().numpy().astype(np.float32))
            print(f"Encoded {min(offset + batch_size, len(texts))}/{len(texts)} "
                  f"in {time.monotonic() - start:.1f}s", flush=True)
    return normalize(np.concatenate(outputs, axis=0)[np.argsort(order)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("scifact", "nfcorpus"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.max_length) <= 0 or args.max_length > 256:
        parser.error("batch size and threads must be positive; max length must be 1–256")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(args.threads)
    archive = args.data_dir / f"{args.dataset}.zip"
    corpus, queries, _ = read_beir(archive, args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    documents = [f"{row.get('title', '')} {row['text']}".strip() for row in corpus]
    print(f"{args.dataset}: {len(documents)} documents, {len(queries)} test queries", flush=True)
    doc_vectors = encode(documents, model, tokenizer, args.batch_size, args.max_length)
    query_vectors = encode([row["text"] for row in queries], model, tokenizer, args.batch_size, args.max_length)
    metadata = {
        "dataset": args.dataset, "model": MODEL, "revision": REVISION,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "max_length": args.max_length, "pooling": "attention-mask mean, L2 normalized",
        "torch_version": torch.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output, docs=doc_vectors, queries=query_vectors,
        doc_ids=np.asarray([r["_id"] for r in corpus]),
        query_ids=np.asarray([r["_id"] for r in queries]),
        metadata=np.asarray(json.dumps(metadata)),
    )
    print(f"Saved embeddings to {args.output}", flush=True)


if __name__ == "__main__":
    main()
