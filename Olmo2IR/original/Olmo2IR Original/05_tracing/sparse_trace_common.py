"""Shared sparse lexical tracing helpers.

This path bypasses DuckDB for scoring.  It builds a compact CSR-like cache
directly from the stage-04 Parquet postings:

    term_id -> postings[offset:offset + df]

The matrix value is a raw TF-IDF unit, `tf * idf`.  Query term frequencies are
applied at scoring time.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import heapq
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TRACING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRACING_DIR.parent
for path in (PROJECT_ROOT, TRACING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tracing_common import (
    DEFAULT_KGRAM_SIZE,
    DEFAULT_OUTPUT_ROOT,
    TRACE_VERSION,
    candidate_payload,
    query_context,
    read_jsonl,
    write_json,
)
from olmo2ir.stopwords import STOPWORDS


_SPARSE_BUILD_TERM_LOOKUPS: dict[int, dict[str, tuple[int, float]]] = {}
_SPARSE_BUILD_SENTENCE_ID_TO_COL: dict[str, int] = {}
_SPARSE_BUILD_INDPTR: np.ndarray | None = None
_SPARSE_SCORE_CACHE: "SparseTfidfCache | None" = None


def _fill_sparse_partition_worker(
    partition_number: int,
    partition_count: int,
    partition_id: int,
    posting_path: str,
    indices_path: str,
    data_path: str,
    sentence_indices_path: str,
    sentence_data_path: str,
) -> dict[str, Any]:
    """Fill the CSR slices for one term-hash posting partition."""

    pq = required_pyarrow()
    indptr = _SPARSE_BUILD_INDPTR
    if indptr is None:
        raise RuntimeError("Sparse build worker started without indptr.")
    term_lookup = _SPARSE_BUILD_TERM_LOOKUPS.get(partition_id, {})
    cursors = {
        term_id: int(indptr[term_id])
        for term_id, _idf_value in term_lookup.values()
    }
    filled_counts = {
        term_id: 0
        for term_id in cursors
    }
    indices = np.load(indices_path, mmap_mode="r+")
    data = np.load(data_path, mmap_mode="r+")
    sentence_indices = np.load(sentence_indices_path, mmap_mode="r+")
    sentence_data = np.load(sentence_data_path, mmap_mode="r+")
    started = time.perf_counter()
    rows_seen = 0
    rows_kept = 0
    missing_sentence_ids: list[str] = []

    parquet_file = pq.ParquetFile(posting_path)
    for batch in parquet_file.iter_batches(
        columns=["term", "sentence_id", "tf"],
        batch_size=250_000,
    ):
        term_values = batch.column(batch.schema.get_field_index("term")).to_pylist()
        sentence_values = batch.column(batch.schema.get_field_index("sentence_id")).to_pylist()
        tf_values = np.asarray(
            batch.column(batch.schema.get_field_index("tf")).to_numpy(zero_copy_only=False),
            dtype=np.float32,
        )
        rows_seen += len(term_values)
        for offset, raw_term in enumerate(term_values):
            term_entry = term_lookup.get(str(raw_term))
            if term_entry is None:
                continue
            term_id, idf_value = term_entry
            sentence_id = str(sentence_values[offset])
            sentence_col = _SPARSE_BUILD_SENTENCE_ID_TO_COL.get(sentence_id)
            if sentence_col is None:
                if len(missing_sentence_ids) < 10:
                    missing_sentence_ids.append(sentence_id)
                continue
            position = cursors[term_id]
            indices[position] = sentence_col
            data[position] = tf_values[offset] * idf_value
            sentence_indices[position] = sentence_col
            sentence_data[position] = data[position]
            cursors[term_id] += 1
            filled_counts[term_id] += 1
            rows_kept += 1

    for term_id in sorted(cursors):
        start = int(indptr[term_id])
        end = cursors[term_id]
        if end - start <= 1:
            continue
        term_cols = np.asarray(indices[start:end], dtype=np.uint32).copy()
        term_scores = np.asarray(data[start:end], dtype=np.float32).copy()
        impact_order = np.lexsort((term_cols, -term_scores))
        indices[start:end] = term_cols[impact_order]
        data[start:end] = term_scores[impact_order]
        sentence_order = np.argsort(term_cols, kind="mergesort")
        sentence_indices[start:end] = term_cols[sentence_order]
        sentence_data[start:end] = term_scores[sentence_order]

    indices.flush()
    data.flush()
    sentence_indices.flush()
    sentence_data.flush()
    return {
        "partition_number": partition_number,
        "partition_count": partition_count,
        "partition_id": partition_id,
        "rows_seen": rows_seen,
        "rows_kept": rows_kept,
        "filled_counts": filled_counts,
        "missing_sentence_ids": missing_sentence_ids,
        "seconds": time.perf_counter() - started,
    }


def completed_query_ids(path: Path) -> set[str]:
    """Return completed query ids from an existing sparse trace JSONL."""

    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"Cannot resume from malformed trace JSONL at {path}:{line_number}. "
                    "Remove the incomplete line or rerun without --resume."
                ) from exc
            query_id = row.get("query_sentence_id")
            if isinstance(query_id, str) and query_id:
                completed.add(query_id)
    return completed


def resolve_index_dir(index: str) -> tuple[Path, Path | None, dict[str, Any] | None]:
    """Resolve an index directory and optional stopword-filtered catalog manifest."""

    raw_index = Path(index).expanduser().resolve()
    if raw_index.is_dir():
        index_dir = raw_index
        duckdb_path = raw_index / "index.duckdb"
    else:
        index_dir = raw_index.parent
        duckdb_path = raw_index
    catalog_manifest_path = duckdb_path.with_suffix(duckdb_path.suffix + ".manifest.json")
    catalog_manifest = (
        json.loads(catalog_manifest_path.read_text(encoding="utf-8"))
        if catalog_manifest_path.exists()
        else None
    )
    return index_dir, duckdb_path if duckdb_path.exists() else None, catalog_manifest


def required_pyarrow() -> Any:
    """Import pyarrow.parquet or fail with a clear message."""

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("pyarrow is required for sparse lexical tracing.") from exc
    return pq


def build_document_lookup(parquet_module: Any, cache_dir: Path, index_dir: Path) -> int:
    """Build doc_id -> provenance lookup from subcorpus document Parquets."""

    import pyarrow as pa

    document_paths: list[Path] = []
    manifest_path = index_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for subcorpus in manifest.get("subcorpora", []):
            root = Path(str(subcorpus)).expanduser().resolve() / "documents"
            if root.exists():
                document_paths.extend(sorted(root.rglob("*.parquet")))
    if not document_paths:
        return 0

    output_path = cache_dir / "document_lookup.parquet"
    writer = None
    rows_written = 0
    base_columns = [
        "doc_id",
        "source_doc_id",
        "subset",
        "shard_id",
        "row_index",
        "retention_path",
    ]
    try:
        for path in document_paths:
            columns = set(parquet_module.ParquetFile(path).schema_arrow.names)
            if "doc_id" not in columns:
                continue
            read_columns = [column for column in base_columns if column in columns]
            table = parquet_module.read_table(path, columns=read_columns)
            values = {name: table[name] for name in read_columns}
            row_count = table.num_rows
            output = {
                "doc_id": values["doc_id"],
                "source_doc_id": values.get("source_doc_id", pa.nulls(row_count, pa.string())),
                "subset": values.get("subset", pa.nulls(row_count, pa.string())),
                "shard_id": values.get("shard_id", pa.nulls(row_count, pa.string())),
                "row_index": values.get("row_index", pa.nulls(row_count, pa.int64())),
                "retention_path": values.get(
                    "retention_path",
                    pa.array(["unknown"] * row_count, type=pa.string()),
                ),
            }
            out_table = pa.table(output)
            if writer is None:
                writer = parquet_module.ParquetWriter(output_path, out_table.schema, compression="zstd")
            writer.write_table(out_table)
            rows_written += row_count
    finally:
        if writer is not None:
            writer.close()
    return rows_written


def build_sparse_cache(
    index: str,
    cache_dir: Path,
    *,
    rebuild: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    """Build the sparse TF-IDF postings cache if missing."""

    global _SPARSE_BUILD_INDPTR, _SPARSE_BUILD_SENTENCE_ID_TO_COL, _SPARSE_BUILD_TERM_LOOKUPS

    pq = required_pyarrow()
    import pyarrow as pa

    index_dir, duckdb_path, catalog_manifest = resolve_index_dir(index)
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files", {})
        if (
            manifest.get("posting_order") != "score_desc"
            or "indices_by_sentence" not in files
            or "data_by_sentence" not in files
        ):
            raise SystemExit(
                f"Sparse cache at {cache_dir} uses the old posting layout. "
                "Rebuild it with --rebuild-sparse-cache."
            )
        return manifest

    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if catalog_manifest and isinstance(catalog_manifest.get("stats"), dict):
        stats = dict(catalog_manifest["stats"])
    else:
        stats_path = index_dir / "collection_stats.json"
        if not stats_path.exists():
            raise SystemExit(f"Missing collection stats: {stats_path}")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    filter_stopwords = bool(
        catalog_manifest
        and catalog_manifest.get("stopword_filter", {}).get("enabled")
    )

    lexicon_path = index_dir / "lexicon.parquet"
    if not lexicon_path.exists():
        raise SystemExit(f"Missing lexicon: {lexicon_path}")
    posting_paths = sorted((index_dir / "postings").glob("partition_id=*/postings.parquet"))
    if not posting_paths:
        raise SystemExit(f"No posting partitions found under {index_dir / 'postings'}")

    lexicon_table = pq.read_table(
        lexicon_path,
        columns=["term", "sentence_frequency", "partition_id"],
    )
    terms: list[str] = []
    sentence_frequencies: list[int] = []
    partition_ids: list[int] = []
    for row in lexicon_table.to_pylist():
        term = str(row["term"])
        if filter_stopwords and term in STOPWORDS:
            continue
        terms.append(term)
        sentence_frequencies.append(int(row["sentence_frequency"]))
        partition_ids.append(int(row["partition_id"]))

    indexed_sentence_count = int(
        stats.get("indexed_sentence_count")
        or stats.get("sentence_count")
        or 0
    )
    if indexed_sentence_count <= 0:
        raise SystemExit("Collection stats are missing a positive indexed_sentence_count.")
    df = np.asarray(sentence_frequencies, dtype=np.float64)
    idf = (np.log((indexed_sentence_count + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
    sentence_frequency = np.asarray(sentence_frequencies, dtype=np.uint64)
    partition_id = np.asarray(partition_ids, dtype=np.uint32)
    partition_term_lookups: dict[int, dict[str, tuple[int, float]]] = {}
    for term_id, term in enumerate(terms):
        term_partition_id = int(partition_id[term_id])
        partition_term_lookups.setdefault(term_partition_id, {})[term] = (
            term_id,
            float(idf[term_id]),
        )

    total_nnz = int(sentence_frequency.sum())
    if total_nnz <= 0:
        raise SystemExit("Sparse cache would be empty; no term sentence frequencies found.")
    if len(terms) >= np.iinfo(np.uint32).max:
        raise SystemExit("Too many terms for uint32 sparse cache ids.")

    indptr = np.zeros(len(terms) + 1, dtype=np.uint64)
    indptr[1:] = np.cumsum(sentence_frequency, dtype=np.uint64)
    np.save(cache_dir / "indptr.npy", indptr)
    indices = np.lib.format.open_memmap(
        cache_dir / "indices.npy",
        mode="w+",
        dtype=np.uint32,
        shape=(total_nnz,),
    )
    data = np.lib.format.open_memmap(
        cache_dir / "data_tfidf.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_nnz,),
    )
    indices_by_sentence = np.lib.format.open_memmap(
        cache_dir / "indices_by_sentence.npy",
        mode="w+",
        dtype=np.uint32,
        shape=(total_nnz,),
    )
    data_by_sentence = np.lib.format.open_memmap(
        cache_dir / "data_tfidf_by_sentence.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_nnz,),
    )

    sentence_stats_path = index_dir / "sentence_stats.parquet"
    if not sentence_stats_path.exists():
        raise SystemExit(f"Missing sentence stats: {sentence_stats_path}")
    sentence_id_to_col: dict[str, int] = {}
    sentence_ids: list[str] = []
    doc_ids: list[str] = []
    sentence_started = time.perf_counter()
    for batch in pq.ParquetFile(sentence_stats_path).iter_batches(
        columns=["sentence_id", "doc_id"],
        batch_size=250_000,
    ):
        batch_sentence_ids = batch.column(batch.schema.get_field_index("sentence_id")).to_pylist()
        batch_doc_ids = batch.column(batch.schema.get_field_index("doc_id")).to_pylist()
        for sentence_id_value, doc_id_value in zip(batch_sentence_ids, batch_doc_ids):
            sentence_id = str(sentence_id_value)
            if sentence_id in sentence_id_to_col:
                continue
            sentence_col = len(sentence_ids)
            if sentence_col >= np.iinfo(np.uint32).max:
                raise SystemExit("Too many sentences for uint32 sparse cache ids.")
            sentence_id_to_col[sentence_id] = sentence_col
            sentence_ids.append(sentence_id)
            doc_ids.append(str(doc_id_value))

    print(
        "[sparse-cache] build start "
        f"index_dir={index_dir} cache_dir={cache_dir} terms={len(terms)} "
        f"posting_rows={total_nnz} sentences={len(sentence_ids)} "
        f"filter_stopwords={filter_stopwords}",
        flush=True,
    )
    print(
        "[sparse-cache] sentence lookup "
        f"rows={len(sentence_ids)} seconds={time.perf_counter() - sentence_started:.3f}",
        flush=True,
    )
    indices.flush()
    data.flush()
    indices_by_sentence.flush()
    data_by_sentence.flush()

    _SPARSE_BUILD_TERM_LOOKUPS = partition_term_lookups
    _SPARSE_BUILD_SENTENCE_ID_TO_COL = sentence_id_to_col
    _SPARSE_BUILD_INDPTR = indptr

    partition_jobs: list[tuple[int, int, Path]] = []
    for path in posting_paths:
        partition_id_from_path = int(path.parent.name.split("=", 1)[1])
        partition_jobs.append((len(partition_jobs) + 1, partition_id_from_path, path))

    cache_workers = max(1, min(int(workers), len(partition_jobs)))
    observed_counts = np.zeros(len(terms), dtype=np.uint64)
    rows_seen = 0
    rows_kept = 0

    def record_partition_result(result: dict[str, Any]) -> None:
        nonlocal rows_seen, rows_kept
        if result["missing_sentence_ids"]:
            examples = ", ".join(result["missing_sentence_ids"])
            raise SystemExit(
                "Sparse cache partition fill found postings whose sentence ids "
                f"are absent from {sentence_stats_path}: {examples}"
            )
        rows_seen += int(result["rows_seen"])
        rows_kept += int(result["rows_kept"])
        for term_id, count in result["filled_counts"].items():
            observed_counts[int(term_id)] += int(count)
        print(
            "[sparse-cache] partition "
            f"{result['partition_number']}/{result['partition_count']} "
            f"partition_id={result['partition_id']} rows_seen={result['rows_seen']} "
            f"rows_kept={result['rows_kept']} seconds={result['seconds']:.3f}",
            flush=True,
        )

    print(
        "[sparse-cache] filling postings "
        f"workers={cache_workers} partitions={len(partition_jobs)}",
        flush=True,
    )
    if cache_workers == 1:
        for partition_number, partition_id_from_path, path in partition_jobs:
            record_partition_result(
                _fill_sparse_partition_worker(
                    partition_number,
                    len(partition_jobs),
                    partition_id_from_path,
                    str(path),
                    str(cache_dir / "indices.npy"),
                    str(cache_dir / "data_tfidf.npy"),
                    str(cache_dir / "indices_by_sentence.npy"),
                    str(cache_dir / "data_tfidf_by_sentence.npy"),
                )
            )
    else:
        try:
            mp_context = mp.get_context("fork")
        except ValueError:
            raise SystemExit(
                "Parallel sparse cache build requires a multiprocessing fork context. "
                "Rerun with --sparse-cache-workers 1 on this platform."
            )
        try:
            executor = ProcessPoolExecutor(max_workers=cache_workers, mp_context=mp_context)
        except OSError as exc:
            cache_workers = 1
            print(
                "[sparse-cache] parallel worker pool unavailable; "
                f"falling back to workers=1 reason={exc}",
                flush=True,
            )
            executor = None
        if executor is None:
            for partition_number, partition_id_from_path, path in partition_jobs:
                record_partition_result(
                    _fill_sparse_partition_worker(
                        partition_number,
                        len(partition_jobs),
                        partition_id_from_path,
                        str(path),
                        str(cache_dir / "indices.npy"),
                        str(cache_dir / "data_tfidf.npy"),
                        str(cache_dir / "indices_by_sentence.npy"),
                        str(cache_dir / "data_tfidf_by_sentence.npy"),
                    )
                )
        else:
            futures = [
                executor.submit(
                    _fill_sparse_partition_worker,
                    partition_number,
                    len(partition_jobs),
                    partition_id_from_path,
                    str(path),
                    str(cache_dir / "indices.npy"),
                    str(cache_dir / "data_tfidf.npy"),
                    str(cache_dir / "indices_by_sentence.npy"),
                    str(cache_dir / "data_tfidf_by_sentence.npy"),
                )
                for partition_number, partition_id_from_path, path in partition_jobs
            ]
            try:
                for future in as_completed(futures):
                    record_partition_result(future.result())
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

    if not np.array_equal(observed_counts, sentence_frequency):
        bad_terms = int(np.count_nonzero(observed_counts != sentence_frequency))
        raise SystemExit(
            f"Sparse cache fill mismatch for {bad_terms} terms. "
            "The selected lexicon sentence frequencies do not match postings."
    )
    _SPARSE_BUILD_TERM_LOOKUPS = {}
    _SPARSE_BUILD_SENTENCE_ID_TO_COL = {}
    _SPARSE_BUILD_INDPTR = None
    partition_term_lookups = {}
    sentence_id_to_col = {}
    indices.flush()
    data.flush()
    indices_by_sentence.flush()
    data_by_sentence.flush()

    terms_table = pa.table(
        {
            "term_id": pa.array(np.arange(len(terms), dtype=np.uint32)),
            "term": pa.array(terms),
            "idf": pa.array(idf),
            "sentence_frequency": pa.array(sentence_frequency),
            "partition_id": pa.array(partition_id),
        }
    )
    pq.write_table(terms_table, cache_dir / "terms.parquet", compression="zstd")

    sentence_lookup_path = cache_dir / "sentence_lookup.parquet"
    sentence_writer = None
    try:
        for start in range(0, len(sentence_ids), 1_000_000):
            end = min(start + 1_000_000, len(sentence_ids))
            table = pa.table(
                {
                    "sentence_col": pa.array(np.arange(start, end, dtype=np.uint32)),
                    "sentence_id": pa.array(sentence_ids[start:end]),
                    "doc_id": pa.array(doc_ids[start:end]),
                }
            )
            if sentence_writer is None:
                sentence_writer = pq.ParquetWriter(
                    sentence_lookup_path,
                    table.schema,
                    compression="zstd",
                )
            sentence_writer.write_table(table)
    finally:
        if sentence_writer is not None:
            sentence_writer.close()
    document_rows = build_document_lookup(pq, cache_dir, index_dir)

    manifest = {
        "trace_version": TRACE_VERSION,
        "artifact": "sparse_tfidf_cache",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "index": str(Path(index).expanduser().resolve()),
        "index_dir": str(index_dir),
        "duckdb": str(duckdb_path) if duckdb_path else None,
        "filter_stopwords": filter_stopwords,
        "cache_workers": cache_workers,
        "terms": len(terms),
        "sentences": len(sentence_ids),
        "posting_rows": int(total_nnz),
        "document_lookup_rows": document_rows,
        "weighting": "tfidf_raw_dot",
        "posting_order": "score_desc",
        "random_access_order": "sentence_col_asc",
        "files": {
            "indptr": "indptr.npy",
            "indices": "indices.npy",
            "data": "data_tfidf.npy",
            "indices_by_sentence": "indices_by_sentence.npy",
            "data_by_sentence": "data_tfidf_by_sentence.npy",
            "terms": "terms.parquet",
            "sentence_lookup": "sentence_lookup.parquet",
            "document_lookup": "document_lookup.parquet" if document_rows else None,
        },
    }
    write_json(manifest_path, manifest)
    print(
        "[sparse-cache] build complete "
        f"cache_dir={cache_dir} elapsed_seconds={manifest['elapsed_seconds']}",
        flush=True,
    )
    return manifest


class SparseTfidfCache:
    """Memory-mapped sparse TF-IDF cache."""

    def __init__(self, cache_dir: Path):
        pq = required_pyarrow()
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.exists():
            raise SystemExit(f"Sparse cache manifest not found: {manifest_path}")
        self.cache_dir = cache_dir
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = self.manifest["files"]
        self.indptr = np.load(cache_dir / files["indptr"], mmap_mode="r")
        self.indices = np.load(cache_dir / files["indices"], mmap_mode="r")
        self.data = np.load(cache_dir / files["data"], mmap_mode="r")
        self.indices_by_sentence = np.load(cache_dir / files["indices_by_sentence"], mmap_mode="r")
        self.data_by_sentence = np.load(cache_dir / files["data_by_sentence"], mmap_mode="r")
        term_table = pq.read_table(cache_dir / files["terms"])
        term_rows = term_table.to_pylist()
        self.terms = [str(row["term"]) for row in term_rows]
        self.term_to_id = {term: index for index, term in enumerate(self.terms)}
        self.idf = np.asarray(term_table["idf"].to_numpy(zero_copy_only=False), dtype=np.float32)
        self.sentence_frequency = np.asarray(
            term_table["sentence_frequency"].to_numpy(zero_copy_only=False),
            dtype=np.uint64,
        )
        self.partition_id = np.asarray(
            term_table["partition_id"].to_numpy(zero_copy_only=False),
            dtype=np.uint32,
        )
        sentence_table = pq.read_table(cache_dir / files["sentence_lookup"])
        self.sentence_ids = sentence_table["sentence_id"].to_pylist()
        self.doc_ids = sentence_table["doc_id"].to_pylist()
        document_lookup = files.get("document_lookup")
        self.provenance_by_doc_id: dict[str, dict[str, Any]] = {}
        if document_lookup:
            for row in pq.read_table(cache_dir / str(document_lookup)).to_pylist():
                self.provenance_by_doc_id[str(row["doc_id"])] = {
                    "subset": row.get("subset"),
                    "shard_id": row.get("shard_id"),
                    "row_index": row.get("row_index"),
                    "source_doc_id": row.get("source_doc_id"),
                    "retention_path": row.get("retention_path"),
                }
        self.term_kgram_index: KgramResolver | None = None

    def term_slice(self, term_id: int) -> tuple[int, int]:
        return int(self.indptr[term_id]), int(self.indptr[term_id + 1])

    def hit_for_col(
        self,
        *,
        col: int,
        rank: int,
        score: float,
        matched_terms: list[str],
    ) -> dict[str, Any]:
        sentence_id = self.sentence_ids[col]
        doc_id = self.doc_ids[col]
        return {
            "rank": rank,
            "score": score,
            "sentence_id": sentence_id,
            "doc_id": doc_id,
            "sentence_text": None,
            "sentence_index": None,
            "char_start": None,
            "char_end": None,
            "matched_term_count": len(matched_terms),
            "matched_terms": ",".join(matched_terms),
            **self.provenance_by_doc_id.get(str(doc_id), {}),
        }


class KgramResolver:
    """In-memory k-gram vocabulary resolver over cached term ids."""

    def __init__(self, cache: SparseTfidfCache, index: str, *, kgram_size: int):
        pq = required_pyarrow()
        index_dir, _, catalog_manifest = resolve_index_dir(index)
        filter_stopwords = bool(
            catalog_manifest
            and catalog_manifest.get("stopword_filter", {}).get("enabled")
        )
        path = index_dir / "term_kgrams.parquet"
        if not path.exists():
            raise SystemExit(f"Missing term k-grams: {path}")
        started = time.perf_counter()
        self.kgram_size = kgram_size
        self.term_kgram_count = np.zeros(len(cache.terms), dtype=np.uint16)
        gram_terms: dict[str, list[int]] = {}
        table = pq.read_table(path, columns=["term", "gram", "k", "term_kgram_count"])
        for row in table.to_pylist():
            if int(row["k"]) != kgram_size:
                continue
            term = str(row["term"])
            if filter_stopwords and term in STOPWORDS:
                continue
            term_id = cache.term_to_id.get(term)
            if term_id is None:
                continue
            gram_terms.setdefault(str(row["gram"]), []).append(term_id)
            self.term_kgram_count[term_id] = int(row["term_kgram_count"])
        self.gram_to_term_ids = {
            gram: np.asarray(sorted(set(term_ids)), dtype=np.uint32)
            for gram, term_ids in gram_terms.items()
        }
        print(
            "[sparse-kgram] resolver loaded "
            f"grams={len(self.gram_to_term_ids)} seconds={time.perf_counter() - started:.3f}",
            flush=True,
        )

    def resolve_query(
        self,
        cache: SparseTfidfCache,
        term_counts: dict[str, int],
        query_term_kgrams: dict[str, list[str]],
        *,
        candidate_selection_mode: str,
        candidate_selection_cutoff: float,
        min_query_term_length: int,
    ) -> dict[int, float]:
        """Resolve one query's terms to cached vocabulary ids by k-gram Jaccard."""

        weights: dict[int, float] = {}
        for query_term in sorted(term_counts):
            if len(query_term) < min_query_term_length:
                continue
            grams = sorted({str(gram) for gram in query_term_kgrams.get(query_term, []) if gram})
            if not grams:
                continue
            candidate_arrays = [
                self.gram_to_term_ids[gram]
                for gram in grams
                if gram in self.gram_to_term_ids
            ]
            if not candidate_arrays:
                continue
            candidates = np.concatenate(candidate_arrays)
            term_ids, overlaps = np.unique(candidates, return_counts=True)
            denominator = (
                len(grams)
                + self.term_kgram_count[term_ids].astype(np.float32)
                - overlaps.astype(np.float32)
            )
            jaccard = overlaps.astype(np.float32) / denominator
            order = sorted(
                range(len(term_ids)),
                key=lambda index: (
                    -float(jaccard[index]),
                    int(cache.sentence_frequency[int(term_ids[index])]),
                    cache.terms[int(term_ids[index])],
                ),
            )
            keep_count = 1
            if candidate_selection_mode == "fraction":
                keep_count = max(1, int(math.ceil(len(order) * candidate_selection_cutoff)))
            for local_index in order[:keep_count]:
                term_id = int(term_ids[local_index])
                query_tf = float(term_counts[query_term])
                weights[term_id] = weights.get(term_id, 0.0) + query_tf
        return weights


def exact_score_for_col(
    cache: SparseTfidfCache,
    term_weights: dict[int, float],
    col: int,
) -> tuple[float, list[str]]:
    """Return the exact score for one candidate via sentence-sorted term slices."""

    score = 0.0
    matched: list[str] = []
    for term_id, weight in sorted(term_weights.items()):
        start, end = cache.term_slice(term_id)
        postings = cache.indices_by_sentence[start:end]
        position = int(np.searchsorted(postings, col))
        if position < len(postings) and int(postings[position]) == col:
            score += float(cache.data_by_sentence[start + position]) * float(weight)
            matched.append(cache.terms[term_id])
    return score, matched


def score_one_query_impact(
    cache: SparseTfidfCache,
    term_weights: dict[int, float],
    *,
    top_k: int,
    check_every: int,
) -> list[tuple[int, float, list[str]]]:
    """Score one query with chunked impact-list access and NRA-style bounds."""

    if not term_weights:
        return []
    lists: list[tuple[int, float, int, int]] = []
    for term_id, weight in sorted(term_weights.items()):
        start, end = cache.term_slice(term_id)
        if end > start and weight > 0.0:
            lists.append((term_id, float(weight), start, end))
    if not lists:
        return []

    lists.sort(
        key=lambda item: (
            -float(cache.data[item[2]]) * item[1],
            int(cache.sentence_frequency[item[0]]),
            item[0],
        )
    )
    pointers = [0] * len(lists)
    bounds = [
        float(cache.data[start]) * weight
        for _term_id, weight, start, _end in lists
    ]
    chunk_depth = max(1, int(check_every))
    accumulators: dict[int, float] = {}
    mask_word_count = (len(lists) + 63) // 64
    seen_masks: dict[int, int | tuple[int, ...]] = {}
    pruned_cols: set[int] = set()
    last_top_cols: set[int] = set()
    terminated = False

    while True:
        active = False
        col_chunks: list[np.ndarray] = []
        score_chunks: list[np.ndarray] = []
        mask_chunks: list[np.ndarray] = []
        for local_index, (_term_id, weight, start, end) in enumerate(lists):
            pointer = pointers[local_index]
            if start + pointer >= end:
                bounds[local_index] = 0.0
                continue
            active = True
            slice_start = start + pointer
            slice_end = min(slice_start + chunk_depth, end)
            col_chunks.append(np.asarray(cache.indices[slice_start:slice_end], dtype=np.uint32))
            score_chunks.append(
                np.asarray(cache.data[slice_start:slice_end], dtype=np.float32)
                * np.float32(weight)
            )
            bit = np.uint64(1 << (local_index % 64))
            if mask_word_count == 1:
                mask_chunks.append(
                    np.full(
                        slice_end - slice_start,
                        bit,
                        dtype=np.uint64,
                    )
                )
            else:
                chunk_masks = np.zeros(
                    (slice_end - slice_start, mask_word_count),
                    dtype=np.uint64,
                )
                chunk_masks[:, local_index // 64] = bit
                mask_chunks.append(chunk_masks)
            pointer += slice_end - slice_start
            pointers[local_index] = pointer
            bounds[local_index] = (
                float(cache.data[start + pointer]) * weight
                if start + pointer < end
                else 0.0
            )
        if not active:
            break
        if col_chunks:
            if len(col_chunks) == 1:
                cols = col_chunks[0]
                scores = score_chunks[0]
                masks = mask_chunks[0]
            else:
                cols = np.concatenate(col_chunks)
                scores = np.concatenate(score_chunks)
                masks = np.concatenate(mask_chunks, axis=0)
            if len(cols) > 1:
                order = np.argsort(cols, kind="mergesort")
                cols = cols[order]
                scores = scores[order]
                masks = masks[order]
            starts = np.r_[0, np.flatnonzero(np.diff(cols)) + 1]
            summed_scores = np.add.reduceat(scores, starts)
            merged_masks = np.bitwise_or.reduceat(masks, starts, axis=0)
            unique_cols = cols[starts]
            for index, col_value in enumerate(unique_cols):
                col = int(col_value)
                if col in pruned_cols:
                    continue
                accumulators[col] = (
                    accumulators.get(col, 0.0) + float(summed_scores[index])
                )
                if mask_word_count == 1:
                    seen_masks[col] = int(seen_masks.get(col, 0)) | int(merged_masks[index])
                else:
                    existing = seen_masks.get(col)
                    merged = merged_masks[index]
                    if existing is None:
                        seen_masks[col] = tuple(int(value) for value in merged)
                    else:
                        seen_masks[col] = tuple(
                            int(existing[word_index]) | int(merged[word_index])
                            for word_index in range(mask_word_count)
                        )

        if len(accumulators) < top_k:
            continue

        acc_cols = np.fromiter(accumulators.keys(), dtype=np.uint32, count=len(accumulators))
        acc_scores = np.fromiter(accumulators.values(), dtype=np.float64, count=len(accumulators))
        if len(acc_scores) > top_k:
            top_indexes = np.argpartition(-acc_scores, top_k - 1)[:top_k]
        else:
            top_indexes = np.arange(len(acc_scores))
        kth_lower = float(np.min(acc_scores[top_indexes]))
        top_cols = {int(acc_cols[index]) for index in top_indexes}
        unseen_upper = float(sum(bounds))
        max_other_upper = unseen_upper
        if mask_word_count == 1:
            seen_array = np.fromiter(
                (seen_masks[int(col)] for col in acc_cols),
                dtype=np.uint64,
                count=len(acc_cols),
            )
        else:
            seen_array = np.empty((len(acc_cols), mask_word_count), dtype=np.uint64)
            for row_index, col_value in enumerate(acc_cols):
                seen_array[row_index] = seen_masks[int(col_value)]
        candidate_upper = acc_scores.copy()
        for local_index, bound in enumerate(bounds):
            if bound == 0.0:
                continue
            bit = np.uint64(1 << (local_index % 64))
            if mask_word_count == 1:
                missing = (seen_array & bit) == 0
            else:
                missing = (seen_array[:, local_index // 64] & bit) == 0
            candidate_upper += missing.astype(np.float64) * float(bound)
        is_top = np.zeros(len(acc_cols), dtype=bool)
        is_top[top_indexes] = True
        challenger_mask = ~is_top
        if np.any(challenger_mask):
            kept_challenger_mask = challenger_mask & (candidate_upper >= kth_lower)
            if np.any(kept_challenger_mask):
                max_other_upper = max(
                    max_other_upper,
                    float(np.max(candidate_upper[kept_challenger_mask])),
                )
            pruned = acc_cols[challenger_mask & (candidate_upper < kth_lower)]
            for col_value in pruned:
                col = int(col_value)
                del accumulators[col]
                del seen_masks[col]
                pruned_cols.add(col)
        if kth_lower > max_other_upper:
            last_top_cols = top_cols
            terminated = True
            break

    if not accumulators:
        return []
    if not terminated:
        last_top_cols = {
            int(col)
            for col, _score in heapq.nlargest(
                min(top_k, len(accumulators)),
                accumulators.items(),
                key=lambda item: (item[1], -item[0]),
            )
        }

    finalized: list[tuple[int, float, list[str]]] = []
    for col in last_top_cols:
        exact_score, matched_terms = exact_score_for_col(cache, term_weights, col)
        finalized.append((col, exact_score, matched_terms))
    finalized.sort(key=lambda item: (-item[1], item[0]))
    return finalized[:top_k]


def resolve_sparse_term_weights(
    cache: SparseTfidfCache,
    resolver: str,
    term_counts: dict[str, int],
    query_term_kgrams: dict[str, list[str]],
    *,
    candidate_selection_mode: str,
    candidate_selection_cutoff: float,
    min_query_term_length: int,
) -> dict[int, float]:
    """Resolve one query representation to cached term ids."""

    if resolver == "exact":
        weights: dict[int, float] = {}
        for term, count in sorted(term_counts.items()):
            term_id = cache.term_to_id.get(term)
            if term_id is not None:
                weights[term_id] = weights.get(term_id, 0.0) + float(count)
        return weights
    if cache.term_kgram_index is None:
        raise RuntimeError("Sparse k-gram worker started without a k-gram resolver.")
    return cache.term_kgram_index.resolve_query(
        cache,
        term_counts,
        query_term_kgrams,
        candidate_selection_mode=candidate_selection_mode,
        candidate_selection_cutoff=candidate_selection_cutoff,
        min_query_term_length=min_query_term_length,
    )


def resolve_and_score_sparse_query(
    cache: SparseTfidfCache,
    resolver: str,
    term_counts: dict[str, int],
    query_term_kgrams: dict[str, list[str]],
    *,
    top_k: int,
    check_every: int,
    candidate_selection_mode: str,
    candidate_selection_cutoff: float,
    min_query_term_length: int,
) -> tuple[list[tuple[int, float, list[str]]], float, float, int, int, int]:
    """Resolve and score one sparse query."""

    resolve_started = time.perf_counter()
    term_weights = resolve_sparse_term_weights(
        cache,
        resolver,
        term_counts,
        query_term_kgrams,
        candidate_selection_mode=candidate_selection_mode,
        candidate_selection_cutoff=candidate_selection_cutoff,
        min_query_term_length=min_query_term_length,
    )
    resolve_seconds = time.perf_counter() - resolve_started
    score_started = time.perf_counter()
    hits = score_one_query_impact(
        cache,
        term_weights,
        top_k=top_k,
        check_every=check_every,
    )
    score_seconds = time.perf_counter() - score_started
    resolved_sentence_frequency = int(
        sum(int(cache.sentence_frequency[term_id]) for term_id in term_weights)
    )
    resolved_partitions = len(
        {int(cache.partition_id[term_id]) for term_id in term_weights}
    )
    return (
        hits,
        resolve_seconds,
        score_seconds,
        len(term_weights),
        resolved_partitions,
        resolved_sentence_frequency,
    )


def _resolve_and_score_sparse_query_worker(
    resolver: str,
    term_counts: dict[str, int],
    query_term_kgrams: dict[str, list[str]],
    top_k: int,
    check_every: int,
    candidate_selection_mode: str,
    candidate_selection_cutoff: float,
    min_query_term_length: int,
) -> tuple[list[tuple[int, float, list[str]]], float, float, int, int, int]:
    if _SPARSE_SCORE_CACHE is None:
        raise RuntimeError("Sparse score worker started without a cache.")
    return resolve_and_score_sparse_query(
        _SPARSE_SCORE_CACHE,
        resolver,
        term_counts,
        query_term_kgrams,
        top_k=top_k,
        check_every=check_every,
        candidate_selection_mode=candidate_selection_mode,
        candidate_selection_cutoff=candidate_selection_cutoff,
        min_query_term_length=min_query_term_length,
    )


def run_sparse_trace(args: argparse.Namespace, *, resolver: str, method: str) -> None:
    """Run sparse tracing for exact or k-gram query-term resolution."""

    global _SPARSE_SCORE_CACHE

    started = time.perf_counter()
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")
    if args.query_batch_size <= 0:
        raise SystemExit("--query-batch-size must be positive.")
    if args.progress_every <= 0:
        raise SystemExit("--progress-every must be positive.")
    if args.timing_every <= 0:
        raise SystemExit("--timing-every must be positive.")
    if args.sparse_cache_workers <= 0:
        raise SystemExit("--sparse-cache-workers must be positive.")
    if args.score_workers <= 0:
        raise SystemExit("--score-workers must be positive.")
    if args.impact_check_every <= 0:
        raise SystemExit("--impact-check-every must be positive.")
    if not 0.0 <= args.candidate_selection_cutoff <= 1.0:
        raise SystemExit("--candidate-selection-cutoff must be between 0 and 1.")

    representations_path = Path(args.representations).expanduser().resolve()
    if not representations_path.exists():
        raise SystemExit(f"Query representations not found: {representations_path}")

    cache_dir = Path(args.sparse_cache_dir).expanduser().resolve()
    cache_manifest = build_sparse_cache(
        args.index,
        cache_dir,
        rebuild=args.rebuild_sparse_cache,
        workers=args.sparse_cache_workers,
    )
    cache = SparseTfidfCache(cache_dir)
    if resolver == "kgram":
        cache.term_kgram_index = KgramResolver(cache, args.index, kgram_size=args.kgram_size)
    _SPARSE_SCORE_CACHE = cache

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / f"{method}_sentence_traces.jsonl"
    candidate_path = output_dir / f"{method}_candidate_hits.jsonl"
    completed_ids = completed_query_ids(trace_path) if args.resume else set()
    hit_count = (
        sum(1 for line in candidate_path.open("r", encoding="utf-8") if line.strip())
        if args.resume and candidate_path.exists()
        else 0
    )
    output_mode = "a" if args.resume else "w"

    print(
        f"[{method}] start index={args.index} representations={representations_path} "
        f"cache_dir={cache_dir} top_k={args.top_k} scorer=impact "
        f"query_batch_size={args.query_batch_size} score_workers={args.score_workers}",
        flush=True,
    )
    if args.resume:
        print(
            f"[{method}] resume completed_queries={len(completed_ids)} "
            f"existing_candidate_hits={hit_count}",
            flush=True,
        )

    query_count = 0
    processed_count = 0
    skipped_count = 0
    pending: list[dict[str, Any]] = []
    score_pool: ProcessPoolExecutor | None = None
    if args.score_workers > 1:
        try:
            mp_context = mp.get_context("fork")
            score_pool = ProcessPoolExecutor(
                max_workers=args.score_workers,
                mp_context=mp_context,
            )
        except (OSError, ValueError) as exc:
            print(
                f"[{method}] impact score worker pool unavailable; "
                f"falling back to score_workers=1 reason={exc}",
                flush=True,
            )
            score_pool = None

    def flush_batch() -> None:
        nonlocal hit_count, processed_count, pending
        if not pending:
            return
        batch = pending
        pending = []
        print(
            f"[{method}] score batch start first_seen={batch[0]['seen_number']} "
            f"last_seen={batch[-1]['seen_number']} batch_queries={len(batch)}",
            flush=True,
        )

        def write_scored_item(
            item: dict[str, Any],
            scored_hits: list[tuple[int, float, list[str]]],
            *,
            resolve_seconds: float,
            score_seconds: float,
            score_batch_seconds: float,
            resolved_terms: int,
            resolved_partitions: int,
            resolved_sentence_frequency: int,
        ) -> None:
            nonlocal hit_count, processed_count
            candidates = [
                candidate_payload(
                    cache.hit_for_col(
                        col=col,
                        rank=rank,
                        score=score,
                        matched_terms=matched_terms,
                    )
                )
                for rank, (col, score, matched_terms) in enumerate(scored_hits, start=1)
            ]
            context = query_context(item["row"])
            hit_count += len(candidates)
            processed_count += 1
            for candidate in candidates:
                candidate_file.write(
                    json.dumps(
                        {
                            **context,
                            "method": method,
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
                        "matches": {method: candidates},
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            candidate_file.flush()
            trace_file.flush()
            if processed_count % args.timing_every == 0:
                print(
                    f"[{method}] query seen={item['seen_number']} processed={processed_count} "
                    f"skipped={skipped_count} query_sentence_id={item['query_id']} "
                    f"query_terms={len(item['term_counts'])} "
                    f"resolved_terms={resolved_terms} "
                    f"resolved_partitions={resolved_partitions} "
                    f"resolved_sentence_frequency={resolved_sentence_frequency} "
                    f"resolve_seconds={resolve_seconds:.3f} "
                    f"score_seconds={score_seconds:.3f} "
                    f"score_batch_seconds={score_batch_seconds:.3f} "
                    f"batch_queries={len(batch)} hits={len(candidates)} total_hits={hit_count}",
                    flush=True,
                )
            if item["seen_number"] % args.progress_every == 0:
                print(
                    f"[{method}] seen {item['seen_number']} query sentences "
                    f"processed={processed_count} skipped={skipped_count} hits={hit_count}",
                    flush=True,
                )

        score_started = time.perf_counter()
        if score_pool is None:
            for item in batch:
                (
                    scored_hits,
                    resolve_seconds,
                    score_seconds,
                    resolved_terms,
                    resolved_partitions,
                    resolved_sentence_frequency,
                ) = resolve_and_score_sparse_query(
                    cache,
                    resolver,
                    item["term_counts"],
                    item["query_term_kgrams"],
                    top_k=args.top_k,
                    check_every=args.impact_check_every,
                    candidate_selection_mode=args.candidate_selection_mode,
                    candidate_selection_cutoff=args.candidate_selection_cutoff,
                    min_query_term_length=args.min_kgram_term_length,
                )
                write_scored_item(
                    item,
                    scored_hits,
                    resolve_seconds=resolve_seconds,
                    score_seconds=score_seconds,
                    score_batch_seconds=time.perf_counter() - score_started,
                    resolved_terms=resolved_terms,
                    resolved_partitions=resolved_partitions,
                    resolved_sentence_frequency=resolved_sentence_frequency,
                )
        else:
            futures = {
                score_pool.submit(
                    _resolve_and_score_sparse_query_worker,
                    resolver,
                    item["term_counts"],
                    item["query_term_kgrams"],
                    args.top_k,
                    args.impact_check_every,
                    args.candidate_selection_mode,
                    args.candidate_selection_cutoff,
                    args.min_kgram_term_length,
                ): item
                for item in batch
            }
            for future in as_completed(futures):
                (
                    scored_hits,
                    resolve_seconds,
                    score_seconds,
                    resolved_terms,
                    resolved_partitions,
                    resolved_sentence_frequency,
                ) = future.result()
                write_scored_item(
                    futures[future],
                    scored_hits,
                    resolve_seconds=resolve_seconds,
                    score_seconds=score_seconds,
                    score_batch_seconds=time.perf_counter() - score_started,
                    resolved_terms=resolved_terms,
                    resolved_partitions=resolved_partitions,
                    resolved_sentence_frequency=resolved_sentence_frequency,
                )
        candidate_file.flush()
        trace_file.flush()

    with trace_path.open(output_mode, encoding="utf-8") as trace_file, candidate_path.open(
        output_mode,
        encoding="utf-8",
    ) as candidate_file:
        try:
            for row in read_jsonl(representations_path):
                query_count += 1
                query_id = row["query_sentence_id"]
                if query_id in completed_ids:
                    skipped_count += 1
                    continue
                term_counts = {
                    str(term): int(count)
                    for term, count in row.get("term_counts", {}).items()
                }
                term_kgrams = {}
                if resolver == "kgram":
                    term_kgrams = {
                        str(item["term"]): [str(gram) for gram in item.get("kgrams", [])]
                        for item in row.get("term_kgrams", [])
                        if isinstance(item, dict) and item.get("term") is not None
                    }
                    if term_counts and not term_kgrams:
                        raise SystemExit(
                            "Sparse k-gram tracing requires rows with term_kgrams. "
                            "Use precompute_kgram_representations.py."
                        )
                pending.append(
                    {
                        "row": row,
                        "seen_number": query_count,
                        "query_id": query_id,
                        "term_counts": term_counts,
                        "query_term_kgrams": term_kgrams,
                    }
                )
                if len(pending) >= args.query_batch_size:
                    flush_batch()
            flush_batch()
        finally:
            if score_pool is not None:
                score_pool.shutdown(wait=True, cancel_futures=True)

    write_json(
        output_dir / "manifest.json",
        {
            "trace_version": TRACE_VERSION,
            "method": method,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "index": str(Path(args.index).expanduser().resolve()),
            "sparse_cache": cache_manifest,
            "representations": str(representations_path),
            "resolver": resolver,
            "weighting": "tfidf_raw_dot",
            "top_k": args.top_k,
            "scorer": "impact",
            "score_workers": args.score_workers,
            "impact_check_every": args.impact_check_every,
            "resume": bool(args.resume),
            "query_batch_size": args.query_batch_size,
            "sparse_cache_workers": args.sparse_cache_workers,
            "query_count": query_count,
            "processed_query_count": processed_count,
            "skipped_query_count": skipped_count,
            "candidate_hit_count": hit_count,
            "term_resolver": {
                "strategy": resolver,
                "kgram_size": args.kgram_size if resolver == "kgram" else None,
                "candidate_score_mode": "jaccard" if resolver == "kgram" else None,
                "candidate_selection_mode": args.candidate_selection_mode if resolver == "kgram" else None,
                "candidate_selection_cutoff": (
                    args.candidate_selection_cutoff
                    if resolver == "kgram" and args.candidate_selection_mode == "fraction"
                    else None
                ),
                "min_kgram_term_length": args.min_kgram_term_length if resolver == "kgram" else None,
            },
            "outputs": {
                "sentence_traces": str(trace_path),
                "candidate_hits": str(candidate_path),
            },
        },
    )
    print(
        f"[{method}] wrote sentence traces to {trace_path} "
        f"seen={query_count} processed={processed_count} skipped={skipped_count}",
        flush=True,
    )


def add_sparse_common_args(parser: argparse.ArgumentParser, *, default_representations: Path, default_output: Path) -> None:
    """Add shared sparse tracing CLI arguments."""

    parser.add_argument("--index", required=True, help="Index directory or index.duckdb path.")
    parser.add_argument(
        "--representations",
        default=str(default_representations),
        help="Query representation JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(default_output),
        help="Directory for sparse trace outputs.",
    )
    parser.add_argument("--sparse-cache-dir", help="Directory for the sparse retrieval cache.")
    parser.add_argument("--rebuild-sparse-cache", action="store_true")
    parser.add_argument(
        "--sparse-cache-workers",
        type=int,
        default=1,
        help="Posting partitions to fill in parallel while building the sparse cache.",
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--timing-every", type=int, default=64)
    parser.add_argument(
        "--score-workers",
        type=int,
        default=1,
        help="Parallel query workers for impact scoring.",
    )
    parser.add_argument(
        "--impact-check-every",
        type=int,
        default=1024,
        help="Postings per term chunk between NumPy aggregation and NRA bound checks.",
    )
    parser.add_argument("--resume", action="store_true")


def finalize_sparse_args(args: argparse.Namespace, *, cache_name: str) -> argparse.Namespace:
    """Fill derived sparse CLI defaults."""

    if not args.sparse_cache_dir:
        index = Path(args.index).expanduser().resolve()
        index_label = index.stem if index.suffix else index.name
        args.sparse_cache_dir = str(
            DEFAULT_OUTPUT_ROOT
            / "sparse_retrieval_cache"
            / f"{index_label}_{cache_name}"
        )
    if not hasattr(args, "candidate_selection_cutoff"):
        args.candidate_selection_cutoff = 1.0
    if not hasattr(args, "candidate_selection_mode"):
        args.candidate_selection_mode = "best"
    if not hasattr(args, "kgram_size"):
        args.kgram_size = DEFAULT_KGRAM_SIZE
    if not hasattr(args, "min_kgram_term_length"):
        args.min_kgram_term_length = 1
    return args
