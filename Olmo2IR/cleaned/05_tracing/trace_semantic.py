#!/usr/bin/env python3
"""Run semantic top-k tracing from precomputed query vectors."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

TRACING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRACING_DIR.parent
for path in (PROJECT_ROOT, TRACING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

from lexical_search import configure_duckdb, relation_exists, resolve_duckdb_path
from tracing_common import (
    DEFAULT_OUTPUT_ROOT,
    TRACE_VERSION,
    candidate_payload,
    manifest_path,
    query_context,
    write_json,
)


def load_vectors(path: Path, *, mode: str, label: str) -> np.ndarray:
    """Load vector arrays either lazily via mmap or fully into memory."""

    started = time.perf_counter()
    if mode == "mmap":
        vectors = np.load(path, mmap_mode="r")
    elif mode == "preload":
        vectors = np.load(path)
    else:
        raise ValueError(f"Unsupported vector load mode: {mode}")
    print(
        "[semantic-trace] vectors "
        f"label={label} mode={mode} shape={tuple(vectors.shape)} dtype={vectors.dtype} "
        f"gb={vectors.nbytes / (1024 ** 3):.3f} seconds={time.perf_counter() - started:.3f}",
        flush=True,
    )
    return vectors


def load_semantic_metadata_for_indexes(
    parquet_module: Any,
    metadata_path: Path,
    indexes: set[int],
) -> dict[int, dict[str, Any]]:
    """Load only metadata rows needed by the final top-k candidate indexes."""

    if not indexes:
        return {}
    import pyarrow as pa

    started = time.perf_counter()
    parquet_file = parquet_module.ParquetFile(metadata_path)
    remaining = set(indexes)
    rows_by_index: dict[int, dict[str, Any]] = {}
    vector_index_column = None
    for batch in parquet_file.iter_batches(batch_size=65_536):
        if vector_index_column is None:
            vector_index_column = batch.schema.get_field_index("vector_index")
            if vector_index_column < 0:
                raise SystemExit("Semantic metadata is missing required column: vector_index")
        batch_indexes = [int(value) for value in batch.column(vector_index_column).to_pylist()]
        positions = [
            position
            for position, vector_index in enumerate(batch_indexes)
            if vector_index in remaining
        ]
        if not positions:
            continue
        for row in batch.take(pa.array(positions, type=pa.int64())).to_pylist():
            vector_index = int(row["vector_index"])
            rows_by_index[vector_index] = row
            remaining.discard(vector_index)
        if not remaining:
            break
    missing = len(indexes) - len(rows_by_index)
    if missing:
        raise SystemExit(f"Semantic metadata is missing {missing} final candidate vector indexes.")
    print(
        "[semantic-trace] metadata loaded "
        f"requested_rows={len(indexes)} seconds={time.perf_counter() - started:.3f}",
        flush=True,
    )
    return rows_by_index


def load_candidate_provenance(
    con: Any | None,
    doc_ids: set[str],
) -> dict[str, dict[str, object]]:
    """Load document provenance once for all final semantic candidate doc ids."""

    if con is None or not doc_ids or not relation_exists(con, "document_provenance"):
        return {}

    started = time.perf_counter()
    con.execute("DROP TABLE IF EXISTS wanted_semantic_doc_ids")
    con.execute("CREATE TEMP TABLE wanted_semantic_doc_ids(doc_id VARCHAR)")
    buffer: list[tuple[str]] = []
    for doc_id in doc_ids:
        buffer.append((doc_id,))
        if len(buffer) >= 100_000:
            con.executemany("INSERT INTO wanted_semantic_doc_ids VALUES (?)", buffer)
            buffer.clear()
    if buffer:
        con.executemany("INSERT INTO wanted_semantic_doc_ids VALUES (?)", buffer)

    result = con.execute(
        """
        SELECT
            wanted.doc_id,
            dp.subset,
            dp.shard_id,
            dp.row_index,
            dp.source_doc_id,
            dp.retention_path
        FROM wanted_semantic_doc_ids wanted
        LEFT JOIN document_provenance dp USING (doc_id)
        """
    )
    provenance_by_doc_id: dict[str, dict[str, object]] = {}
    while True:
        rows = result.fetchmany(65_536)
        if not rows:
            break
        for doc_id, subset, shard_id, row_index, source_doc_id, retention_path in rows:
            provenance_by_doc_id[str(doc_id)] = {
                "subset": subset,
                "shard_id": shard_id,
                "row_index": row_index,
                "source_doc_id": source_doc_id,
                "retention_path": retention_path,
            }
    con.execute("DROP TABLE IF EXISTS wanted_semantic_doc_ids")
    print(
        "[semantic-trace] provenance loaded "
        f"requested_docs={len(doc_ids)} rows={len(provenance_by_doc_id)} "
        f"seconds={time.perf_counter() - started:.3f}",
        flush=True,
    )
    return provenance_by_doc_id


def resolve_score_backend(requested_backend: str, requested_device: str) -> dict[str, Any]:
    """Resolve the semantic scoring backend and device."""

    if requested_backend == "numpy":
        return {"backend": "numpy", "device": None, "torch": None}

    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        if requested_backend == "auto":
            print("[semantic-trace] torch unavailable; falling back to numpy scoring", flush=True)
            return {"backend": "numpy", "device": None, "torch": None}
        raise SystemExit("Torch is required for --score-backend torch.") from exc

    device_name = "cuda" if requested_device == "auto" else requested_device
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        if requested_backend == "auto":
            print("[semantic-trace] cuda unavailable; falling back to numpy scoring", flush=True)
            return {"backend": "numpy", "device": None, "torch": None}
        raise SystemExit(f"Requested Torch device {device_name!r}, but CUDA is not available.")

    device = torch.device(device_name)
    if requested_backend == "auto" and device.type != "cuda":
        print("[semantic-trace] auto backend found no CUDA device; falling back to numpy scoring", flush=True)
        return {"backend": "numpy", "device": None, "torch": None}

    device_label = str(device)
    if device.type == "cuda":
        device_label += f" ({torch.cuda.get_device_name(device)})"
    print(f"[semantic-trace] scorer backend=torch device={device_label}", flush=True)
    return {"backend": "torch", "device": device, "torch": torch}


def score_semantic_topk_numpy(
    semantic_vectors: np.ndarray,
    query_vectors: np.ndarray,
    *,
    top_k: int,
    score_chunk_size: int,
    query_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k semantic scores/indexes using chunked NumPy matmul."""

    query_count = int(query_vectors.shape[0])
    semantic_count = int(semantic_vectors.shape[0])
    kept_k = min(top_k, semantic_count)
    best_scores = np.full((query_count, kept_k), -np.inf, dtype=np.float32)
    best_indexes = np.full((query_count, kept_k), -1, dtype=np.int64)
    if kept_k == 0 or query_count == 0:
        return best_scores, best_indexes

    for start_index in range(0, semantic_count, score_chunk_size):
        end_index = min(start_index + score_chunk_size, semantic_count)
        semantic_chunk = np.asarray(semantic_vectors[start_index:end_index], dtype=np.float32)
        local_k = min(kept_k, semantic_chunk.shape[0])
        for query_start in range(0, query_count, query_batch_size):
            query_end = min(query_start + query_batch_size, query_count)
            query_batch = np.asarray(query_vectors[query_start:query_end], dtype=np.float32)
            scores_by_query = np.asarray(semantic_chunk @ query_batch.T, dtype=np.float32).T
            local_indexes = np.argpartition(scores_by_query, -local_k, axis=1)[:, -local_k:]
            local_scores = np.take_along_axis(scores_by_query, local_indexes, axis=1)
            local_indexes = local_indexes.astype(np.int64) + start_index

            merged_scores = np.concatenate([best_scores[query_start:query_end], local_scores], axis=1)
            merged_indexes = np.concatenate([best_indexes[query_start:query_end], local_indexes], axis=1)
            keep = np.argpartition(merged_scores, -kept_k, axis=1)[:, -kept_k:]
            best_scores[query_start:query_end] = np.take_along_axis(merged_scores, keep, axis=1)
            best_indexes[query_start:query_end] = np.take_along_axis(merged_indexes, keep, axis=1)
    return best_scores, best_indexes


def score_semantic_topk_torch(
    semantic_vectors: np.ndarray,
    query_vectors: np.ndarray,
    *,
    top_k: int,
    score_chunk_size: int,
    query_batch_size: int,
    torch_module: Any,
    device: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k semantic scores/indexes using chunked Torch matmul."""

    query_count = int(query_vectors.shape[0])
    semantic_count = int(semantic_vectors.shape[0])
    kept_k = min(top_k, semantic_count)
    if kept_k == 0 or query_count == 0:
        return (
            np.full((query_count, kept_k), -np.inf, dtype=np.float32),
            np.full((query_count, kept_k), -1, dtype=np.int64),
        )

    torch = torch_module
    with torch.inference_mode():
        best_scores = torch.full((query_count, kept_k), -float("inf"), dtype=torch.float32, device=device)
        best_indexes = torch.full((query_count, kept_k), -1, dtype=torch.long, device=device)
        for start_index in range(0, semantic_count, score_chunk_size):
            end_index = min(start_index + score_chunk_size, semantic_count)
            semantic_chunk = np.asarray(semantic_vectors[start_index:end_index], dtype=np.float32)
            semantic_tensor = torch.as_tensor(semantic_chunk, dtype=torch.float32, device=device)
            local_k = min(kept_k, int(semantic_tensor.shape[0]))
            for query_start in range(0, query_count, query_batch_size):
                query_end = min(query_start + query_batch_size, query_count)
                query_batch = np.asarray(query_vectors[query_start:query_end], dtype=np.float32)
                query_tensor = torch.as_tensor(query_batch, dtype=torch.float32, device=device)
                scores = semantic_tensor @ query_tensor.T
                local_scores, local_indexes = torch.topk(scores, k=local_k, dim=0, largest=True, sorted=False)
                local_scores = local_scores.T
                local_indexes = (local_indexes + start_index).T

                merged_scores = torch.cat([best_scores[query_start:query_end], local_scores], dim=1)
                merged_indexes = torch.cat([best_indexes[query_start:query_end], local_indexes], dim=1)
                kept_scores, keep = torch.topk(merged_scores, k=kept_k, dim=1, largest=True, sorted=False)
                best_scores[query_start:query_end] = kept_scores
                best_indexes[query_start:query_end] = torch.gather(merged_indexes, 1, keep)
            del semantic_tensor
    return best_scores.cpu().numpy(), best_indexes.cpu().numpy()


def score_semantic_topk(
    semantic_vectors: np.ndarray,
    query_vectors: np.ndarray,
    *,
    top_k: int,
    score_chunk_size: int,
    query_batch_size: int,
    scorer: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Score all semantic queries and return top-k scores/indexes per query."""

    started = time.perf_counter()
    backend = str(scorer["backend"])
    print(
        "[semantic-trace] scoring start "
        f"backend={backend} semantic_vectors={int(semantic_vectors.shape[0])} "
        f"query_vectors={int(query_vectors.shape[0])} top_k={top_k} "
        f"score_chunk_size={score_chunk_size} query_batch_size={query_batch_size}",
        flush=True,
    )
    if backend == "torch":
        scores, indexes = score_semantic_topk_torch(
            semantic_vectors,
            query_vectors,
            top_k=top_k,
            score_chunk_size=score_chunk_size,
            query_batch_size=query_batch_size,
            torch_module=scorer["torch"],
            device=scorer["device"],
        )
    else:
        scores, indexes = score_semantic_topk_numpy(
            semantic_vectors,
            query_vectors,
            top_k=top_k,
            score_chunk_size=score_chunk_size,
            query_batch_size=query_batch_size,
        )
    elapsed_seconds = round(time.perf_counter() - started, 3)
    print(
        f"[semantic-trace] scoring complete backend={backend} seconds={elapsed_seconds:.3f}",
        flush=True,
    )
    return scores, indexes, {
        "backend": backend,
        "device": str(scorer["device"]) if scorer.get("device") is not None else None,
        "elapsed_seconds": elapsed_seconds,
    }


def semantic_hits_from_topk(
    scores: np.ndarray,
    indexes: np.ndarray,
    semantic_metadata_by_index: dict[int, dict[str, Any]],
    semantic_manifest: dict[str, Any],
) -> list[dict[str, object]]:
    """Build semantic hit payloads from one query's top-k score/index arrays."""

    semantic_hits: list[dict[str, object]] = []
    if scores.size == 0:
        return semantic_hits
    for rank, item in enumerate(np.argsort(-scores), start=1):
        candidate_vector_index = int(indexes[item])
        if candidate_vector_index < 0:
            continue
        candidate_row = semantic_metadata_by_index[candidate_vector_index]
        semantic_hits.append(
            {
                "rank": rank,
                "score": float(scores[item]),
                "sentence_id": candidate_row["sentence_id"],
                "doc_id": candidate_row["doc_id"],
                "sentence_index": candidate_row.get("sentence_index"),
                "char_start": candidate_row.get("char_start"),
                "char_end": candidate_row.get("char_end"),
                "sentence_text": candidate_row.get("sentence_text"),
                "vector_index": candidate_vector_index,
                "vector_model": semantic_manifest["vector_model"],
            }
        )
    return semantic_hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Run semantic sentence tracing.")
    parser.add_argument("--semantic-index", required=True, help="Semantic sentence index directory.")
    parser.add_argument(
        "--index",
        help="Optional lexical index directory or DuckDB path for document provenance. Defaults to semantic manifest duckdb.",
    )
    parser.add_argument(
        "--representations-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "semantic_representations"),
        help="Directory produced by precompute_semantic_representations.py.",
    )
    parser.add_argument("--query-vectors", help="Explicit query_vectors.npy path.")
    parser.add_argument("--query-metadata", help="Explicit query_vector_metadata.parquet path.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "semantic_traces"),
        help="Directory for semantic trace outputs.",
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--score-chunk-size", type=int, default=250_000)
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=1,
        help="Number of query vectors to score together per semantic vector chunk.",
    )
    parser.add_argument(
        "--score-backend",
        choices=("auto", "numpy", "torch"),
        default="auto",
        help="Semantic scoring backend. 'auto' uses Torch/CUDA when available, otherwise NumPy.",
    )
    parser.add_argument(
        "--score-device",
        default="cuda",
        help="Torch device for --score-backend torch/auto, for example cuda, cuda:0, cpu, or auto.",
    )
    parser.add_argument(
        "--vector-load-mode",
        choices=("mmap", "preload"),
        default="mmap",
        help="Use mmap-backed vectors, or preload query and semantic vectors fully into memory.",
    )
    parser.add_argument("--duckdb-threads", type=int)
    parser.add_argument("--memory-limit", help="Optional DuckDB memory limit, such as 48GB.")
    args = parser.parse_args()

    started = time.perf_counter()
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")
    if args.score_chunk_size <= 0:
        raise SystemExit("--score-chunk-size must be positive.")
    if args.query_batch_size <= 0:
        raise SystemExit("--query-batch-size must be positive.")

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("pyarrow is required for semantic tracing.") from exc

    semantic_dir = Path(args.semantic_index).expanduser().resolve()
    semantic_manifest_path = semantic_dir / "manifest.json"
    if not semantic_manifest_path.exists():
        raise SystemExit(f"Semantic index manifest not found: {semantic_manifest_path}")
    semantic_manifest = json.loads(semantic_manifest_path.read_text(encoding="utf-8"))
    semantic_vectors = load_vectors(
        manifest_path(semantic_dir, semantic_manifest["vectors"]),
        mode=args.vector_load_mode,
        label="semantic",
    )
    semantic_metadata_path = manifest_path(semantic_dir, semantic_manifest["metadata"])
    semantic_metadata_count = int(pq.ParquetFile(semantic_metadata_path).metadata.num_rows)
    if semantic_metadata_count != int(semantic_vectors.shape[0]):
        raise SystemExit("Semantic vector count does not match metadata row count.")

    representations_dir = Path(args.representations_dir).expanduser().resolve()
    query_vectors_path = (
        Path(args.query_vectors).expanduser().resolve()
        if args.query_vectors
        else representations_dir / "query_vectors.npy"
    )
    query_metadata_path = (
        Path(args.query_metadata).expanduser().resolve()
        if args.query_metadata
        else representations_dir / "query_vector_metadata.parquet"
    )
    if not query_vectors_path.exists():
        raise SystemExit(f"Query vectors not found: {query_vectors_path}")
    if not query_metadata_path.exists():
        raise SystemExit(f"Query vector metadata not found: {query_metadata_path}")

    query_vectors = load_vectors(query_vectors_path, mode=args.vector_load_mode, label="query")
    query_metadata = pq.read_table(query_metadata_path).to_pylist()
    if len(query_metadata) != int(query_vectors.shape[0]):
        raise SystemExit("Query vector count does not match query metadata row count.")
    if query_vectors.shape[1] != semantic_vectors.shape[1]:
        raise SystemExit(
            f"Query vector dimension {query_vectors.shape[1]} does not match "
            f"semantic index dimension {semantic_vectors.shape[1]}."
        )
    scorer = resolve_score_backend(args.score_backend, args.score_device)

    con = None
    duckdb_path: Path | None = None
    provenance_source = args.index or semantic_manifest.get("duckdb")
    if provenance_source:
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover
            if args.index:
                raise SystemExit("DuckDB is required when --index is provided.") from exc
        else:
            duckdb_path = resolve_duckdb_path(Path(str(provenance_source)))
            if duckdb_path.exists():
                con = duckdb.connect(str(duckdb_path), read_only=True)
                configure_duckdb(con, args.duckdb_threads, args.memory_limit)
            elif args.index:
                raise SystemExit(f"DuckDB index not found: {duckdb_path}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "semantic_sentence_traces.jsonl"
    candidate_path = output_dir / "semantic_candidate_hits.jsonl"
    topk_scores, topk_indexes, scorer_info = score_semantic_topk(
        semantic_vectors,
        query_vectors,
        top_k=args.top_k,
        score_chunk_size=args.score_chunk_size,
        query_batch_size=args.query_batch_size,
        scorer=scorer,
    )
    semantic_metadata_by_index = load_semantic_metadata_for_indexes(
        pq,
        semantic_metadata_path,
        {int(index) for index in np.asarray(topk_indexes).ravel() if int(index) >= 0},
    )
    candidate_provenance_by_doc_id = load_candidate_provenance(
        con,
        {
            str(row["doc_id"])
            for row in semantic_metadata_by_index.values()
            if row.get("doc_id") not in (None, "")
        },
    )

    hit_count = 0
    with trace_path.open("w", encoding="utf-8") as trace_file, candidate_path.open(
        "w",
        encoding="utf-8",
    ) as candidate_file:
        for query_index, row in enumerate(query_metadata):
            semantic_hits = semantic_hits_from_topk(
                topk_scores[query_index],
                topk_indexes[query_index],
                semantic_metadata_by_index,
                semantic_manifest,
            )
            for hit in semantic_hits:
                hit.update(candidate_provenance_by_doc_id.get(str(hit.get("doc_id")), {}))

            candidates = [candidate_payload(hit) for hit in semantic_hits]
            context = query_context(row)
            hit_count += len(candidates)
            for candidate in candidates:
                candidate_file.write(
                    json.dumps(
                        {
                            **context,
                            "method": "semantic",
                            **candidate,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
            trace_file.write(
                json.dumps(
                    {
                        **context,
                        "matches": {"semantic": candidates},
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            if (query_index + 1) % 100 == 0:
                print(f"[semantic-trace] processed {query_index + 1} query sentences", flush=True)

    if con is not None:
        con.close()
    write_json(
        output_dir / "manifest.json",
        {
            "trace_version": TRACE_VERSION,
            "method": "semantic",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "semantic_index": str(semantic_dir),
            "duckdb": str(duckdb_path) if duckdb_path else None,
            "duckdb_settings": {
                "threads": args.duckdb_threads,
                "memory_limit": args.memory_limit,
            },
            "query_vectors": str(query_vectors_path),
            "query_metadata": str(query_metadata_path),
            "top_k": args.top_k,
            "score_chunk_size": args.score_chunk_size,
            "query_batch_size": args.query_batch_size,
            "score_backend": args.score_backend,
            "score_device": args.score_device,
            "resolved_scorer": scorer_info,
            "vector_load_mode": args.vector_load_mode,
            "query_count": len(query_metadata),
            "candidate_hit_count": hit_count,
            "outputs": {
                "sentence_traces": str(trace_path),
                "candidate_hits": str(candidate_path),
            },
        },
    )
    print(f"Wrote {len(query_metadata)} semantic sentence traces to {trace_path}", flush=True)


if __name__ == "__main__":
    main()
