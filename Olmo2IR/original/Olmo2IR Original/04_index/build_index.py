#!/usr/bin/env python
"""Build a static sentence-level inverted index from subcorpus postings.

The subcorpus stage already emits normalized unigram postings for retained
sentences. This stage owns the reusable retrieval index: it compacts those raw
postings, partitions them by term hash, computes ranking statistics, and writes
a DuckDB catalog over the immutable Parquet artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


INDEX_VERSION = "sentence-unigram-v1"
DEFAULT_PARTITIONS = 64
DEFAULT_KGRAM_SIZE = 3


def parse_args() -> argparse.Namespace:
    """Parse CLI inputs for an index build and return an argparse namespace."""

    parser = argparse.ArgumentParser(
        description="Build a partitioned sentence-level inverted index from subcorpus postings."
    )
    parser.add_argument(
        "--subcorpus",
        action="append",
        required=True,
        help=(
            "Subcorpus output directory. Repeat to integrate lexical and "
            "semantic-rescue outputs into one index."
        ),
    )
    parser.add_argument("--output-dir", required=True, help="Directory for index outputs.")
    parser.add_argument(
        "--duckdb",
        help="Optional DuckDB catalog path. Defaults to <output-dir>/index.duckdb.",
    )
    parser.add_argument(
        "--partitions",
        type=int,
        default=DEFAULT_PARTITIONS,
        help=(
            "Number of term-hash posting partitions. Use the same value for wiki "
            "and full-corpus runs unless you intentionally rebuild the index."
        ),
    )
    parser.add_argument(
        "--kgram-size",
        type=int,
        default=DEFAULT_KGRAM_SIZE,
        help="Character k-gram size for fuzzy query-term matching against the lexicon.",
    )
    parser.add_argument(
        "--duckdb-threads",
        type=int,
        help="DuckDB worker threads. Defaults to DuckDB's own setting.",
    )
    parser.add_argument(
        "--memory-limit",
        help="Optional DuckDB memory limit, such as 64GB.",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Skip raw/partition compaction and only build missing final artifacts from finalized postings.",
    )
    parser.add_argument(
        "--skip-lexicon-jsonl",
        action="store_true",
        help="Skip the human-readable lexicon.jsonl export.",
    )
    parser.add_argument(
        "--skip-document-stats",
        action="store_true",
        help="Skip document_stats.parquet, which is not needed by current tracing scripts.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing index artifacts under the output directory before rebuilding.",
    )
    return parser.parse_args()


def utc_now() -> str:
    """Return the current UTC timestamp as an ISO-like string for manifests."""

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def duckdb_string(value: str) -> str:
    """Convert one Python string input into a safely quoted DuckDB SQL literal."""

    return "'" + value.replace("'", "''") + "'"


def duckdb_string_list(values: Iterable[str]) -> str:
    """Convert string inputs into a DuckDB SQL list literal and return that SQL text."""

    return "[" + ", ".join(duckdb_string(value) for value in values) + "]"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON payload to path via a temporary file; returns no value."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from path and return it, or None when the file is absent."""

    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def discover_parquet_files(directory: Path) -> list[Path]:
    """Return sorted direct child Parquet files from a directory, or an empty list."""

    if not directory.exists():
        return []
    return sorted(path for path in directory.glob("*.parquet") if path.is_file())


def source_signature(path: Path, root: Path) -> dict[str, Any]:
    """Return a restart signature for an input file relative to the subcorpus root."""

    stat = path.stat()
    return {
        "root": str(root),
        "relpath": str(path.relative_to(root)),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def stable_key(value: str) -> str:
    """Return a short deterministic SHA-1 key for compact checkpoint names."""

    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


def marker_matches(marker: Path, expected: dict[str, Any]) -> bool:
    """Return whether a completion marker exists and its signature matches expected."""

    payload = read_json(marker)
    if not payload:
        return False
    return payload.get("status") == "complete" and payload.get("signature") == expected


def clean_for_rebuild(output_dir: Path, duckdb_path: Path) -> None:
    """Delete index-owned artifacts for a forced rebuild; returns no value."""

    for name in (
        "partial_postings",
        "postings",
        "partition_term_stats",
        "checkpoints",
        "manifests",
    ):
        path = output_dir / name
        if path.exists():
            shutil.rmtree(path)
    for name in (
        "lexicon.parquet",
        "lexicon.jsonl",
        "sentence_stats.parquet",
        "document_stats.parquet",
        "collection_stats.json",
        "term_kgrams.parquet",
        "manifest.json",
        "postings.parquet",
        "term_stats.parquet",
    ):
        path = output_dir / name
        if path.exists():
            path.unlink()
    if duckdb_path.exists():
        duckdb_path.unlink()


def prepare_output_dirs(output_dir: Path) -> None:
    """Create the index output directory skeleton needed by build steps."""

    for name in (
        "partial_postings",
        "postings",
        "partition_term_stats",
        "checkpoints/raw_postings",
        "checkpoints/final_partitions",
        "checkpoints/final_artifacts",
        "manifests/finalization",
        "manifests",
    ):
        (output_dir / name).mkdir(parents=True, exist_ok=True)


def configure_duckdb(con: Any, threads: int | None, memory_limit: str | None) -> None:
    """Apply optional thread and memory settings to a DuckDB connection."""

    if threads:
        con.execute(f"PRAGMA threads={int(threads)}")
    if memory_limit:
        con.execute(f"PRAGMA memory_limit={duckdb_string(memory_limit)}")


def ingest_raw_posting_chunk(
    con: Any,
    posting_path: Path,
    subcorpus_dir: Path,
    output_dir: Path,
    partition_count: int,
) -> dict[str, Any]:
    """Partition and compact one raw postings file, returning a checkpoint summary."""

    source_info = source_signature(posting_path, subcorpus_dir)
    signature = {**source_info, "partition_count": partition_count}
    key = stable_key(f"{source_info['root']}\0{source_info['relpath']}")
    marker = output_dir / "checkpoints" / "raw_postings" / f"{key}.complete.json"
    partial_dir = output_dir / "partial_postings" / key

    if marker_matches(marker, signature):
        return {
            "status": "skipped_complete",
            "source": str(posting_path),
            "source_key": key,
            "signature": signature,
        }

    if partial_dir.exists():
        shutil.rmtree(partial_dir)
    partial_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(hash(term) % {partition_count} AS UINTEGER) AS partition_id,
                term::VARCHAR AS term,
                sentence_id::VARCHAR AS sentence_id,
                doc_id::VARCHAR AS doc_id,
                SUM(tf)::UBIGINT AS tf
            FROM read_parquet({duckdb_string(str(posting_path))})
            GROUP BY partition_id, term, sentence_id, doc_id
            ORDER BY partition_id, term, sentence_id
        )
        TO {duckdb_string(str(partial_dir))}
        (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (partition_id))
        """
    )

    part_files = sorted(partial_dir.glob("partition_id=*/*.parquet"))
    summary = {
        "status": "complete",
        "source": str(posting_path),
        "source_key": key,
        "signature": signature,
        "partition_count": partition_count,
        "partial_files": len(part_files),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "completed_at": utc_now(),
    }
    atomic_write_json(marker, summary)
    return summary


def partial_partition_paths(output_dir: Path, partition_id: int) -> list[Path]:
    """Return all intermediate Parquet files for one term-hash partition."""

    pattern = f"*/partition_id={partition_id}/*.parquet"
    return sorted((output_dir / "partial_postings").glob(pattern))


def final_partition_signature(paths: list[Path], partition_id: int, partition_count: int) -> dict[str, Any]:
    """Build the input signature for one finalized partition checkpoint."""

    return {
        "partition_id": partition_id,
        "partition_count": partition_count,
        "inputs": [
            {"path": str(path), "size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in paths
        ],
    }


def files_signature(paths: list[Path]) -> list[dict[str, Any]]:
    """Return a stable signature for a list of file inputs."""

    return [
        {"path": str(path), "size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in sorted(paths)
    ]


def final_artifact_marker(output_dir: Path, name: str) -> Path:
    """Return the completion marker path for one finalization step."""

    return output_dir / "checkpoints" / "final_artifacts" / f"{name}.complete.json"


def final_artifact_payload(
    output_dir: Path,
    name: str,
    signature: dict[str, Any],
    outputs: list[Path],
) -> dict[str, Any] | None:
    """Return a completed artifact marker payload when outputs still exist."""

    marker = final_artifact_marker(output_dir, name)
    if not marker_matches(marker, signature):
        return None
    if not all(path.exists() for path in outputs):
        return None
    payload = read_json(marker) or {}
    return {**payload, "checkpoint_status": payload.get("status"), "status": "skipped_complete"}


def write_final_artifact_marker(
    output_dir: Path,
    name: str,
    signature: dict[str, Any],
    outputs: list[Path],
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write and return one finalization completion marker."""

    payload = {
        "status": "complete",
        "step": name,
        "signature": signature,
        "outputs": [str(path) for path in outputs],
        "completed_at": utc_now(),
    }
    if summary:
        payload.update(summary)
    atomic_write_json(final_artifact_marker(output_dir, name), payload)
    return payload


def log_final_step(name: str, message: str) -> None:
    """Print a named finalization progress line."""

    print(f"[finalize:{name}] {message}", flush=True)


def finalize_posting_partition(
    con: Any,
    output_dir: Path,
    partition_id: int,
    partition_count: int,
) -> dict[str, Any]:
    """Compact one final postings partition and return its completion summary."""

    paths = partial_partition_paths(output_dir, partition_id)
    signature = final_partition_signature(paths, partition_id, partition_count)
    marker = output_dir / "checkpoints" / "final_partitions" / f"{partition_id:05d}.complete.json"
    final_dir = output_dir / "postings" / f"partition_id={partition_id}"
    final_path = final_dir / "postings.parquet"
    stat_path = output_dir / "partition_term_stats" / f"partition_id={partition_id:05d}.parquet"

    if marker_matches(marker, signature) and (
        not paths or (final_path.exists() and stat_path.exists())
    ):
        payload = read_json(marker) or {}
        return {
            "status": "skipped_complete",
            "partition_id": partition_id,
            "partial_files": len(paths),
            "posting_rows": int(payload.get("posting_rows", 0)),
            "term_rows": int(payload.get("term_rows", 0)),
        }

    final_dir.mkdir(parents=True, exist_ok=True)
    for path in (final_path, stat_path):
        if path.exists():
            path.unlink()

    started = time.perf_counter()
    if not paths:
        summary = {
            "status": "complete",
            "partition_id": partition_id,
            "partition_count": partition_count,
            "partial_files": 0,
            "posting_rows": 0,
            "term_rows": 0,
            "signature": signature,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "completed_at": utc_now(),
        }
        atomic_write_json(marker, summary)
        return summary

    path_list_sql = duckdb_string_list(str(path) for path in paths)
    con.execute("DROP TABLE IF EXISTS compact_partition")
    con.execute(
        f"""
        CREATE TEMP TABLE compact_partition AS
        SELECT
            term::VARCHAR AS term,
            sentence_id::VARCHAR AS sentence_id,
            doc_id::VARCHAR AS doc_id,
            SUM(tf)::UBIGINT AS tf
        FROM read_parquet({path_list_sql})
        GROUP BY term, sentence_id, doc_id
        ORDER BY term, sentence_id
        """
    )
    con.execute(
        f"""
        COPY compact_partition
        TO {duckdb_string(str(final_path))}
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                term,
                SUM(tf)::UBIGINT AS collection_frequency,
                COUNT(*)::UBIGINT AS sentence_frequency,
                COUNT(DISTINCT doc_id)::UBIGINT AS document_frequency,
                {partition_id}::UINTEGER AS partition_id
            FROM compact_partition
            GROUP BY term
            ORDER BY term
        )
        TO {duckdb_string(str(stat_path))}
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    posting_rows = con.execute("SELECT COUNT(*) FROM compact_partition").fetchone()[0]
    term_rows = con.execute("SELECT COUNT(DISTINCT term) FROM compact_partition").fetchone()[0]
    con.execute("DROP TABLE IF EXISTS compact_partition")

    summary = {
        "status": "complete",
        "partition_id": partition_id,
        "partition_count": partition_count,
        "partial_files": len(paths),
        "posting_rows": int(posting_rows),
        "term_rows": int(term_rows),
        "signature": signature,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "completed_at": utc_now(),
    }
    atomic_write_json(marker, summary)
    return summary


def parquet_row_count(con: Any, paths: list[Path]) -> int:
    """Count rows across Parquet inputs with DuckDB and return zero for no inputs."""

    if not paths:
        return 0
    result = con.execute(
        f"SELECT COUNT(*) FROM read_parquet({duckdb_string_list(str(path) for path in paths)})"
    ).fetchone()
    return int(result[0])


def discover_subcorpus_files(subcorpus_dirs: list[Path], family: str) -> list[Path]:
    """Return direct child Parquet files for one artifact family across subcorpora."""

    paths: list[Path] = []
    for subcorpus_dir in subcorpus_dirs:
        paths.extend(discover_parquet_files(subcorpus_dir / family))
    return sorted(paths)


def write_final_artifacts(
    con: Any,
    subcorpus_dirs: list[Path],
    output_dir: Path,
    partition_count: int,
    kgram_size: int,
    include_lexicon_jsonl: bool,
    include_document_stats: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write resumable final index artifacts and return collection stats plus step summaries."""

    posting_paths = sorted((output_dir / "postings").glob("partition_id=*/postings.parquet"))
    term_stat_paths = discover_parquet_files(output_dir / "partition_term_stats")
    if not posting_paths:
        raise SystemExit(f"No finalized posting partitions found under {output_dir / 'postings'}")
    if not term_stat_paths:
        raise SystemExit(
            f"No partition term-stat files found under {output_dir / 'partition_term_stats'}"
        )

    finalization: dict[str, Any] = {}

    name = "collection_counts"
    output_path = output_dir / "manifests" / "finalization" / "collection_counts.json"
    sentence_paths = discover_subcorpus_files(subcorpus_dirs, "sentences")
    document_paths = discover_subcorpus_files(subcorpus_dirs, "documents")
    signature = {
        "postings": files_signature(posting_paths),
        "sentences": files_signature(sentence_paths),
        "documents": files_signature(document_paths),
    }
    payload = final_artifact_payload(output_dir, name, signature, [output_path])
    if payload:
        log_final_step(name, f"skipped_complete output={output_path}")
        collection_counts = read_json(output_path) or {}
        finalization[name] = payload
    else:
        log_final_step(name, "start count postings/sentences/documents")
        started = time.perf_counter()
        postings_sql = duckdb_string_list(str(path) for path in posting_paths)
        sentence_count = parquet_row_count(con, sentence_paths)
        document_count = parquet_row_count(con, document_paths)
        posting_counts = con.execute(
            f"""
            SELECT
                COUNT(*)::UBIGINT AS posting_rows,
                COALESCE(SUM(tf), 0)::UBIGINT AS total_term_frequency,
                COUNT(DISTINCT sentence_id)::UBIGINT AS indexed_sentence_count,
                COUNT(DISTINCT doc_id)::UBIGINT AS indexed_document_count
            FROM read_parquet({postings_sql}, hive_partitioning = false)
            """
        ).fetchone()
        posting_rows = int(posting_counts[0])
        total_term_frequency = int(posting_counts[1])
        indexed_sentence_count = int(posting_counts[2])
        indexed_document_count = int(posting_counts[3])
        collection_counts = {
            "sentence_count": sentence_count,
            "document_count": document_count,
            "indexed_sentence_count": indexed_sentence_count,
            "indexed_document_count": indexed_document_count,
            "posting_rows": posting_rows,
            "total_term_frequency": total_term_frequency,
            "average_indexed_sentence_length": (
                total_term_frequency / indexed_sentence_count if indexed_sentence_count else 0.0
            ),
        }
        atomic_write_json(output_path, collection_counts)
        summary = {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "posting_rows": posting_rows,
            "indexed_sentence_count": indexed_sentence_count,
            "indexed_document_count": indexed_document_count,
        }
        finalization[name] = write_final_artifact_marker(
            output_dir, name, signature, [output_path], summary
        )
        log_final_step(
            name,
            (
                f"complete postings={posting_rows} indexed_sentences={indexed_sentence_count} "
                f"elapsed={summary['elapsed_seconds']}s"
            ),
        )

    name = "sentence_stats"
    output_path = output_dir / "sentence_stats.parquet"
    signature = {"postings": files_signature(posting_paths)}
    payload = final_artifact_payload(output_dir, name, signature, [output_path])
    if payload:
        log_final_step(name, f"skipped_complete rows={payload.get('row_count', 'unknown')}")
        finalization[name] = payload
    else:
        log_final_step(name, f"start group postings by sentence_id -> {output_path}")
        started = time.perf_counter()
        if output_path.exists():
            output_path.unlink()
        con.execute(
            f"""
            COPY (
                SELECT
                    sentence_id,
                    any_value(doc_id) AS doc_id,
                    SUM(tf)::UBIGINT AS token_count,
                    COUNT(*)::UBIGINT AS unique_terms
                FROM read_parquet({duckdb_string_list(str(path) for path in posting_paths)}, hive_partitioning = false)
                GROUP BY sentence_id
                ORDER BY sentence_id
            )
            TO {duckdb_string(str(output_path))}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        summary = {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "row_count": int(collection_counts.get("indexed_sentence_count", 0)),
        }
        finalization[name] = write_final_artifact_marker(
            output_dir, name, signature, [output_path], summary
        )
        log_final_step(name, f"complete rows={summary['row_count']} elapsed={summary['elapsed_seconds']}s")

    name = "document_stats"
    if include_document_stats:
        output_path = output_dir / "document_stats.parquet"
        signature = {"postings": files_signature(posting_paths)}
        payload = final_artifact_payload(output_dir, name, signature, [output_path])
        if payload:
            log_final_step(name, f"skipped_complete rows={payload.get('row_count', 'unknown')}")
            finalization[name] = payload
        else:
            log_final_step(name, f"start group postings by doc_id -> {output_path}")
            started = time.perf_counter()
            if output_path.exists():
                output_path.unlink()
            con.execute(
                f"""
                COPY (
                    SELECT
                        doc_id,
                        SUM(tf)::UBIGINT AS token_count,
                        COUNT(DISTINCT sentence_id)::UBIGINT AS indexed_sentence_count,
                        COUNT(*)::UBIGINT AS posting_rows
                    FROM read_parquet({duckdb_string_list(str(path) for path in posting_paths)}, hive_partitioning = false)
                    GROUP BY doc_id
                    ORDER BY doc_id
                )
                TO {duckdb_string(str(output_path))}
                (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            summary = {
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "row_count": int(collection_counts.get("indexed_document_count", 0)),
            }
            finalization[name] = write_final_artifact_marker(
                output_dir, name, signature, [output_path], summary
            )
            log_final_step(
                name,
                f"complete rows={summary['row_count']} elapsed={summary['elapsed_seconds']}s",
            )
    else:
        log_final_step(name, "skipped_optional")
        finalization[name] = {"status": "skipped_optional"}

    name = "lexicon"
    output_path = output_dir / "lexicon.parquet"
    signature = {
        "term_stats": files_signature(term_stat_paths),
        "indexed_sentence_count": int(collection_counts["indexed_sentence_count"]),
    }
    payload = final_artifact_payload(output_dir, name, signature, [output_path])
    if payload:
        vocabulary_size = int(payload.get("row_count", 0))
        log_final_step(name, f"skipped_complete rows={vocabulary_size}")
        finalization[name] = payload
    else:
        log_final_step(name, f"start merge partition term stats -> {output_path}")
        started = time.perf_counter()
        if output_path.exists():
            output_path.unlink()
        con.execute(
            f"""
            COPY (
                SELECT
                    term,
                    collection_frequency,
                    sentence_frequency,
                    document_frequency,
                    ln(({int(collection_counts["indexed_sentence_count"])} - sentence_frequency + 0.5)
                        / (sentence_frequency + 0.5) + 1.0) AS bm25_idf,
                    partition_id
                FROM read_parquet({duckdb_string_list(str(path) for path in term_stat_paths)})
                ORDER BY term
            )
            TO {duckdb_string(str(output_path))}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        vocabulary_size = int(
            con.execute(f"SELECT COUNT(*) FROM read_parquet({duckdb_string(str(output_path))})").fetchone()[0]
        )
        summary = {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "row_count": vocabulary_size,
        }
        finalization[name] = write_final_artifact_marker(
            output_dir, name, signature, [output_path], summary
        )
        log_final_step(name, f"complete rows={vocabulary_size} elapsed={summary['elapsed_seconds']}s")

    name = "lexicon_jsonl"
    if include_lexicon_jsonl:
        lexicon_path = output_dir / "lexicon.parquet"
        output_path = output_dir / "lexicon.jsonl"
        signature = {"lexicon": files_signature([lexicon_path])}
        payload = final_artifact_payload(output_dir, name, signature, [output_path])
        if payload:
            log_final_step(name, f"skipped_complete output={output_path}")
            finalization[name] = payload
        else:
            log_final_step(name, f"start export human-readable lexicon -> {output_path}")
            started = time.perf_counter()
            write_lexicon_jsonl(con, lexicon_path, output_path)
            summary = {"elapsed_seconds": round(time.perf_counter() - started, 3)}
            finalization[name] = write_final_artifact_marker(
                output_dir, name, signature, [output_path], summary
            )
            log_final_step(name, f"complete elapsed={summary['elapsed_seconds']}s")
    else:
        log_final_step(name, "skipped_optional")
        finalization[name] = {"status": "skipped_optional"}

    name = "term_kgrams"
    lexicon_path = output_dir / "lexicon.parquet"
    output_path = output_dir / "term_kgrams.parquet"
    signature = {"lexicon": files_signature([lexicon_path]), "kgram_size": int(kgram_size)}
    payload = final_artifact_payload(output_dir, name, signature, [output_path])
    if payload:
        term_kgram_rows = int(payload.get("row_count", 0))
        log_final_step(name, f"skipped_complete rows={term_kgram_rows}")
        finalization[name] = payload
    else:
        log_final_step(name, f"start build vocabulary k-grams -> {output_path}")
        started = time.perf_counter()
        term_kgram_rows = write_term_kgrams(con, lexicon_path, output_path, kgram_size)
        summary = {"elapsed_seconds": round(time.perf_counter() - started, 3), "row_count": term_kgram_rows}
        finalization[name] = write_final_artifact_marker(
            output_dir, name, signature, [output_path], summary
        )
        log_final_step(name, f"complete rows={term_kgram_rows} elapsed={summary['elapsed_seconds']}s")

    name = "collection_stats"
    output_path = output_dir / "collection_stats.json"
    signature = {
        "partition_count": int(partition_count),
        "kgram_size": int(kgram_size),
        "collection_counts": collection_counts,
        "vocabulary_size": int(vocabulary_size),
        "term_kgram_rows": int(term_kgram_rows),
        "include_lexicon_jsonl": bool(include_lexicon_jsonl),
        "include_document_stats": bool(include_document_stats),
    }
    payload = final_artifact_payload(output_dir, name, signature, [output_path])
    if payload:
        log_final_step(name, f"skipped_complete output={output_path}")
        collection_stats = read_json(output_path) or {}
        finalization[name] = payload
    else:
        log_final_step(name, f"start write {output_path}")
        started = time.perf_counter()
        collection_stats = {
            "index_version": INDEX_VERSION,
            "partition_count": partition_count,
            "kgram_size": kgram_size,
            "sentence_count": int(collection_counts["sentence_count"]),
            "document_count": int(collection_counts["document_count"]),
            "indexed_sentence_count": int(collection_counts["indexed_sentence_count"]),
            "indexed_document_count": int(collection_counts["indexed_document_count"]),
            "posting_rows": int(collection_counts["posting_rows"]),
            "total_term_frequency": int(collection_counts["total_term_frequency"]),
            "vocabulary_size": int(vocabulary_size),
            "term_kgram_rows": int(term_kgram_rows),
            "average_indexed_sentence_length": float(collection_counts["average_indexed_sentence_length"]),
            "optional_artifacts": {
                "lexicon_jsonl": bool(include_lexicon_jsonl),
                "document_stats": bool(include_document_stats),
            },
            "bm25": {"k1": 1.2, "b": 0.75, "idf": "ln((N - df + 0.5)/(df + 0.5) + 1)"},
            "completed_at": utc_now(),
        }
        atomic_write_json(output_path, collection_stats)
        summary = {"elapsed_seconds": round(time.perf_counter() - started, 3)}
        finalization[name] = write_final_artifact_marker(
            output_dir, name, signature, [output_path], summary
        )
        log_final_step(name, f"complete elapsed={summary['elapsed_seconds']}s")

    return collection_stats, finalization


def write_lexicon_jsonl(con: Any, lexicon_path: Path, output_path: Path) -> None:
    """Export the Parquet lexicon to human-readable JSONL; returns no value."""

    tmp = output_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        result = con.execute(
            f"""
            SELECT
                term,
                collection_frequency,
                sentence_frequency,
                document_frequency,
                bm25_idf,
                partition_id
            FROM read_parquet({duckdb_string(str(lexicon_path))})
            ORDER BY term
            """
        )
        while True:
            rows = result.fetchmany(100_000)
            if not rows:
                break
            for row in rows:
                f.write(
                    json.dumps(
                        {
                            "term": row[0],
                            "collection_frequency": int(row[1]),
                            "sentence_frequency": int(row[2]),
                            "document_frequency": int(row[3]),
                            "bm25_idf": float(row[4]),
                            "partition_id": int(row[5]),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
    tmp.replace(output_path)


def write_term_kgrams(con: Any, lexicon_path: Path, output_path: Path, kgram_size: int) -> int:
    """Write character k-grams for fuzzy lookup from query tokens to lexicon terms."""

    if kgram_size <= 0:
        raise ValueError("--kgram-size must be positive")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyArrow is required to write term k-grams.") from exc

    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    writer = None
    total_rows = 0
    result = con.execute(
        f"""
        SELECT term
        FROM read_parquet({duckdb_string(str(lexicon_path))})
        ORDER BY term
        """
    )
    try:
        while True:
            rows = result.fetchmany(50_000)
            if not rows:
                break
            kgram_rows: list[dict[str, Any]] = []
            for (term,) in rows:
                padded = f"^{term}$"
                grams = (
                    sorted({padded[index : index + kgram_size] for index in range(len(padded) - kgram_size + 1)})
                    if len(padded) >= kgram_size
                    else [padded]
                )
                for gram in grams:
                    kgram_rows.append(
                        {
                            "k": kgram_size,
                            "gram": gram,
                            "term": term,
                            "term_kgram_count": len(grams),
                        }
                    )
            table = pa.Table.from_pylist(kgram_rows)
            if writer is None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
            total_rows += len(kgram_rows)
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(output_path)
    return total_rows


def create_duckdb_catalog(
    con: Any,
    duckdb_path: Path,
    subcorpus_dirs: list[Path],
    output_dir: Path,
    collection_stats: dict[str, Any],
) -> dict[str, Any]:
    """Create DuckDB views/tables over index and subcorpus artifacts."""

    name = "duckdb_catalog"
    posting_paths = sorted((output_dir / "postings").glob("partition_id=*/postings.parquet"))
    sentence_paths = discover_subcorpus_files(subcorpus_dirs, "sentences")
    document_paths = discover_subcorpus_files(subcorpus_dirs, "documents")
    document_stats_path = output_dir / "document_stats.parquet"
    include_document_stats = bool(
        collection_stats.get("optional_artifacts", {}).get("document_stats", True)
    )
    catalog_inputs = [
        output_dir / "collection_stats.json",
        output_dir / "lexicon.parquet",
        output_dir / "term_kgrams.parquet",
        output_dir / "sentence_stats.parquet",
    ]
    if include_document_stats and document_stats_path.exists():
        catalog_inputs.append(document_stats_path)
    signature = {
        "postings": files_signature(posting_paths),
        "sentences": files_signature(sentence_paths),
        "documents": files_signature(document_paths),
        "catalog_inputs": files_signature(catalog_inputs),
        "include_document_stats": include_document_stats,
    }
    payload = final_artifact_payload(output_dir, name, signature, [duckdb_path])
    if payload:
        log_final_step(name, f"skipped_complete output={duckdb_path}")
        return payload

    log_final_step(name, f"start refresh DuckDB catalog -> {duckdb_path}")
    started = time.perf_counter()
    con.execute(
        "CREATE OR REPLACE TABLE collection_stats AS "
        f"SELECT * FROM read_json_auto({duckdb_string(str(output_dir / 'collection_stats.json'))})"
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW lexicon AS
        SELECT * FROM read_parquet({duckdb_string(str(output_dir / 'lexicon.parquet'))})
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW term_kgrams AS
        SELECT * FROM read_parquet({duckdb_string(str(output_dir / 'term_kgrams.parquet'))})
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW postings AS
        SELECT
            term,
            sentence_id,
            doc_id,
            tf,
            CAST(hash(term) % {int(collection_stats['partition_count'])} AS UINTEGER) AS partition_id
        FROM read_parquet({duckdb_string_list(str(path) for path in posting_paths)}, hive_partitioning = false)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW sentence_stats AS
        SELECT * FROM read_parquet({duckdb_string(str(output_dir / 'sentence_stats.parquet'))})
        """
    )
    if include_document_stats and document_stats_path.exists():
        con.execute(
            f"""
            CREATE OR REPLACE VIEW document_stats AS
            SELECT * FROM read_parquet({duckdb_string(str(document_stats_path))})
            """
        )
    else:
        con.execute("DROP VIEW IF EXISTS document_stats")

    if sentence_paths:
        con.execute(
            f"""
            CREATE OR REPLACE VIEW sentences AS
            SELECT * FROM read_parquet({duckdb_string_list(str(path) for path in sentence_paths)}, union_by_name = true)
            """
        )
    if document_paths:
        con.execute(
            f"""
            CREATE OR REPLACE VIEW documents AS
            SELECT * FROM read_parquet({duckdb_string_list(str(path) for path in document_paths)}, union_by_name = true)
            """
        )
        create_document_provenance_view(con)
    con.execute(
        """
        CREATE OR REPLACE TABLE index_metadata AS
        SELECT
            ? AS index_version,
            ? AS duckdb_path,
            ? AS output_dir,
            ? AS subcorpus_dirs,
            ? AS created_at
        """,
        [
            INDEX_VERSION,
            str(duckdb_path),
            str(output_dir),
            json.dumps([str(path) for path in subcorpus_dirs], sort_keys=True),
            utc_now(),
        ],
    )
    summary = {"elapsed_seconds": round(time.perf_counter() - started, 3)}
    payload = write_final_artifact_marker(output_dir, name, signature, [duckdb_path], summary)
    log_final_step(name, f"complete elapsed={summary['elapsed_seconds']}s")
    return payload


def relation_columns(con: Any, relation: str) -> set[str]:
    """Return column names for a DuckDB relation, or an empty set if unavailable."""

    try:
        rows = con.execute(f"PRAGMA table_info({relation})").fetchall()
    except Exception:
        return set()
    return {str(row[1]) for row in rows}


def optional_document_expr(
    columns: set[str],
    column: str,
    alias: str | None = None,
    default_sql: str = "NULL",
) -> str:
    """Return a SELECT expression for an optional document column or SQL default."""

    output_name = alias or column
    if column in columns:
        return f"{column} AS {output_name}"
    return f"{default_sql} AS {output_name}"


def create_document_provenance_view(con: Any) -> None:
    """Expose normalized document provenance from varying document schemas."""

    columns = relation_columns(con, "documents")
    if not columns or "doc_id" not in columns:
        return

    match_counts_expr = (
        optional_document_expr(columns, "match_counts_json", "match_counts")
        if "match_counts_json" in columns
        else optional_document_expr(columns, "match_counts")
    )
    metadata_expr = (
        optional_document_expr(columns, "metadata_json", "metadata")
        if "metadata_json" in columns
        else optional_document_expr(columns, "metadata")
    )

    select_exprs = [
        "doc_id",
        optional_document_expr(columns, "source_doc_id"),
        optional_document_expr(columns, "subset"),
        optional_document_expr(columns, "split"),
        optional_document_expr(columns, "shard_id"),
        optional_document_expr(columns, "row_index"),
        optional_document_expr(columns, "retention_path", default_sql="'lexical'"),
        optional_document_expr(columns, "match_terms"),
        match_counts_expr,
        metadata_expr,
    ]
    con.execute(
        f"""
        CREATE OR REPLACE VIEW document_provenance AS
        SELECT
            {", ".join(select_exprs)}
        FROM documents
        """
    )


def build_index(
    subcorpus_dirs: list[Path],
    output_dir: Path,
    duckdb_path: Path,
    partition_count: int = DEFAULT_PARTITIONS,
    kgram_size: int = DEFAULT_KGRAM_SIZE,
    duckdb_threads: int | None = None,
    memory_limit: str | None = None,
    force: bool = False,
    finalize_only: bool = False,
    skip_lexicon_jsonl: bool = False,
    skip_document_stats: bool = False,
) -> dict[str, Any]:
    """Run the full index build and return the manifest describing produced artifacts."""

    if force and finalize_only:
        raise ValueError("--force cannot be combined with --finalize-only")
    if partition_count <= 0:
        raise ValueError("--partitions must be positive")
    if kgram_size <= 0:
        raise ValueError("--kgram-size must be positive")
    if not subcorpus_dirs:
        raise ValueError("At least one --subcorpus directory is required")

    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("DuckDB is required to build the index.") from exc

    subcorpus_dirs = [path.expanduser().resolve() for path in subcorpus_dirs]
    output_dir = output_dir.expanduser().resolve()
    duckdb_path = duckdb_path.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        clean_for_rebuild(output_dir, duckdb_path)
    prepare_output_dirs(output_dir)

    posting_paths = discover_subcorpus_files(subcorpus_dirs, "sentence_postings")
    if not posting_paths and not finalize_only:
        roots = ", ".join(str(path / "sentence_postings") for path in subcorpus_dirs)
        raise SystemExit(f"No raw posting Parquet files found under {roots}")

    started_at = utc_now()
    started = time.perf_counter()
    con = duckdb.connect(str(duckdb_path))
    configure_duckdb(con, duckdb_threads, memory_limit)

    raw_summaries: list[dict[str, Any]] = []
    if finalize_only:
        print("[raw] skipped_by_finalize_only", flush=True)
    else:
        for index, posting_path in enumerate(posting_paths, start=1):
            subcorpus_dir = next(root for root in subcorpus_dirs if posting_path.is_relative_to(root))
            summary = ingest_raw_posting_chunk(
                con,
                posting_path,
                subcorpus_dir,
                output_dir,
                partition_count,
            )
            raw_summaries.append(summary)
            print(
                f"[raw {index}/{len(posting_paths)}] {summary['status']} {posting_path.name}",
                flush=True,
            )

    partition_summaries: list[dict[str, Any]] = []
    if finalize_only:
        print("[partition] skipped_by_finalize_only", flush=True)
    else:
        for partition_id in range(partition_count):
            summary = finalize_posting_partition(con, output_dir, partition_id, partition_count)
            partition_summaries.append(summary)
            print(
                f"[partition {partition_id + 1}/{partition_count}] {summary['status']} "
                f"rows={summary.get('posting_rows', 0)}",
                flush=True,
            )

    collection_stats, finalization = write_final_artifacts(
        con,
        subcorpus_dirs,
        output_dir,
        partition_count,
        kgram_size,
        include_lexicon_jsonl=not skip_lexicon_jsonl,
        include_document_stats=not skip_document_stats,
    )
    finalization["duckdb_catalog"] = create_duckdb_catalog(
        con, duckdb_path, subcorpus_dirs, output_dir, collection_stats
    )
    con.close()

    manifest = {
        "index_version": INDEX_VERSION,
        "subcorpora": [str(path) for path in subcorpus_dirs],
        "duckdb": str(duckdb_path),
        "output_dir": str(output_dir),
        "partition_count": partition_count,
        "kgram_size": kgram_size,
        "finalize_only": finalize_only,
        "optional_artifacts": {
            "lexicon_jsonl": not skip_lexicon_jsonl,
            "document_stats": not skip_document_stats,
        },
        "raw_posting_files": len(posting_paths),
        "raw_posting_files_completed": sum(
            1 for summary in raw_summaries if summary["status"] == "complete"
        ),
        "raw_posting_files_skipped": sum(
            1 for summary in raw_summaries if summary["status"] == "skipped_complete"
        ),
        "final_partitions_completed": sum(
            1 for summary in partition_summaries if summary["status"] == "complete"
        ),
        "final_partitions_skipped": sum(
            1 for summary in partition_summaries if summary["status"] == "skipped_complete"
        ),
        "postings_dir": str(output_dir / "postings"),
        "lexicon": str(output_dir / "lexicon.parquet"),
        "lexicon_jsonl": None if skip_lexicon_jsonl else str(output_dir / "lexicon.jsonl"),
        "term_kgrams": str(output_dir / "term_kgrams.parquet"),
        "sentence_stats": str(output_dir / "sentence_stats.parquet"),
        "document_stats": None if skip_document_stats else str(output_dir / "document_stats.parquet"),
        "collection_stats": str(output_dir / "collection_stats.json"),
        "final_artifacts": finalization,
        "started_at": started_at,
        "built_at": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "stats": collection_stats,
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    atomic_write_json(output_dir / "manifests" / "build.json", manifest)
    return manifest


def main() -> None:
    """CLI entry point: parse inputs, build the index, and print a short summary."""

    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    duckdb_path = Path(args.duckdb).expanduser().resolve() if args.duckdb else output_dir / "index.duckdb"
    manifest = build_index(
        subcorpus_dirs=[Path(path) for path in args.subcorpus],
        output_dir=output_dir,
        duckdb_path=duckdb_path,
        partition_count=args.partitions,
        kgram_size=args.kgram_size,
        duckdb_threads=args.duckdb_threads,
        memory_limit=args.memory_limit,
        force=args.force,
        finalize_only=args.finalize_only,
        skip_lexicon_jsonl=args.skip_lexicon_jsonl,
        skip_document_stats=args.skip_document_stats,
    )
    print(
        f"Wrote {manifest['index_version']} index to {manifest['output_dir']} "
        f"with {manifest['stats']['vocabulary_size']} terms and "
        f"{manifest['stats']['posting_rows']} postings.",
        flush=True,
    )


if __name__ == "__main__":
    main()
