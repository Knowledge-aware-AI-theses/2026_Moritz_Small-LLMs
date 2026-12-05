"""Shared local DuckDB cache helpers for stage-05 tracing."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from lexical_search import (
    average_indexed_sentence_length,
    bm25_unit_score_sql,
    configure_duckdb,
    duckdb_string,
    index_output_dir,
)


def default_cache_dir(trace_name: str) -> Path:
    """Return a per-job cache directory, preferring node-local scratch."""

    configured = os.environ.get("OLMO2IR_TRACE_CACHE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    scratch_root = (
        os.environ.get("SLURM_TMPDIR")
        or os.environ.get("TMPDIR")
        or tempfile.gettempdir()
    )
    job_id = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
    return Path(scratch_root).expanduser().resolve() / f"olmo2ir-trace-{trace_name}-{job_id}"


def posting_partition_sources(index_dir: Path) -> list[tuple[int, Path]]:
    """Return finalized posting partition ids and paths."""

    source_paths = sorted((index_dir / "postings").glob("partition_id=*/postings.parquet"))
    if not source_paths:
        raise SystemExit(f"No finalized posting partitions found under {index_dir / 'postings'}")
    sources: list[tuple[int, Path]] = []
    for source in source_paths:
        try:
            partition_id = int(source.parent.name.split("=", 1)[1])
        except (IndexError, ValueError) as exc:
            raise SystemExit(f"Unexpected posting partition path: {source}") from exc
        sources.append((partition_id, source))
    return sorted(sources)


def source_relation_exists(con: Any, relation: str) -> bool:
    """Return whether an attached source relation can be selected."""

    try:
        con.execute(f"SELECT * FROM source_index.{relation} LIMIT 0")
    except Exception:
        return False
    return True


def configure_cache_storage(con: Any, *, log_prefix: str) -> dict[str, object]:
    """Apply cache-local storage settings before materializing large tables."""

    info: dict[str, object] = {}
    force_compression = os.environ.get(
        "OLMO2IR_TRACE_CACHE_FORCE_COMPRESSION",
        "uncompressed",
    ).strip()
    if force_compression.lower() in {"auto", "none"}:
        force_compression = ""
    disabled_compression = os.environ.get(
        "OLMO2IR_TRACE_CACHE_DISABLED_COMPRESSION",
        "alprd,fsst,bitpacking",
    ).strip()
    if disabled_compression.lower() in {"auto", "none"}:
        disabled_compression = ""

    if force_compression:
        try:
            con.execute(
                f"PRAGMA force_compression={duckdb_string(force_compression)}"
            )
            info["force_compression"] = force_compression
            print(
                f"{log_prefix} cache storage force_compression={force_compression}",
                flush=True,
            )
        except Exception as exc:
            info["force_compression_error"] = str(exc)
            print(
                f"{log_prefix} cache storage warning "
                f"force_compression={force_compression} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )

    if disabled_compression:
        try:
            con.execute(
                "SET disabled_compression_methods = "
                f"{duckdb_string(disabled_compression)}"
            )
            info["disabled_compression_methods"] = disabled_compression
            print(
                f"{log_prefix} cache storage "
                f"disabled_compression_methods={disabled_compression}",
                flush=True,
            )
        except Exception as exc:
            info["disabled_compression_methods_error"] = str(exc)
            print(
                f"{log_prefix} cache storage warning "
                f"disabled_compression_methods={disabled_compression} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if not force_compression:
                try:
                    con.execute("PRAGMA force_compression='uncompressed'")
                    info["force_compression_fallback"] = "uncompressed"
                    print(
                        f"{log_prefix} cache storage "
                        "force_compression_fallback=uncompressed",
                        flush=True,
                    )
                except Exception as fallback_exc:
                    info["force_compression_fallback_error"] = str(fallback_exc)
                    print(
                        f"{log_prefix} cache storage warning "
                        f"force_compression_fallback=uncompressed failed: {fallback_exc}",
                        file=sys.stderr,
                        flush=True,
                    )

    return info


def materialize_postings(con: Any, index_dir: Path, *, log_prefix: str) -> dict[str, object]:
    """Materialize filtered postings into the local DuckDB cache."""

    started = time.perf_counter()
    if not source_relation_exists(con, "postings"):
        raise SystemExit("Cannot cache index locally; missing source relation: postings")
    sources = posting_partition_sources(index_dir)
    source_bytes = sum(path.stat().st_size for _, path in sources)
    print(
        f"{log_prefix} cache materializing "
        f"relation=postings source_partitions={len(sources)} "
        f"source_gb={source_bytes / (1024 ** 3):.2f} order=partition_id,term,sentence_id",
        flush=True,
    )
    con.execute(
        """
        CREATE TABLE postings (
            term VARCHAR,
            sentence_id VARCHAR,
            doc_id VARCHAR,
            tf UBIGINT,
            partition_id VARCHAR
        )
        """
    )
    for source_number, (partition_id, source) in enumerate(sources, start=1):
        con.execute(
            f"""
            INSERT INTO postings
            SELECT
                p.term::VARCHAR AS term,
                p.sentence_id::VARCHAR AS sentence_id,
                p.doc_id::VARCHAR AS doc_id,
                p.tf::UBIGINT AS tf,
                {duckdb_string(str(partition_id))} AS partition_id
            FROM read_parquet({duckdb_string(str(source))}, hive_partitioning = false) p
            JOIN lexicon l ON p.term = l.term
            WHERE l.partition_id = {int(partition_id)}
            ORDER BY p.term, p.sentence_id
            """
        )
        if source_number == 1 or source_number % 8 == 0 or source_number == len(sources):
            print(
                f"{log_prefix} cache materializing "
                f"relation=postings partitions={source_number}/{len(sources)} "
                f"seconds={time.perf_counter() - started:.3f}",
                flush=True,
            )
    row_count = con.execute("SELECT COUNT(*) FROM postings").fetchone()[0]
    elapsed_seconds = round(time.perf_counter() - started, 3)
    print(
        f"{log_prefix} cache materialized "
        f"relation=postings rows={int(row_count)} seconds={elapsed_seconds:.3f}",
        flush=True,
    )
    return {
        "posting_cache_relation": "postings",
        "posting_cache_layout": "partitioned_duckdb_table",
        "posting_cache_order": "partition_id,term,sentence_id",
        "posting_partitions": len(sources),
        "source_posting_gb": round(source_bytes / (1024 ** 3), 3),
        "posting_rows": int(row_count),
        "postings_elapsed_seconds": elapsed_seconds,
    }


def materialize_bm25_postings(
    con: Any,
    index_dir: Path,
    *,
    k1: float,
    b: float,
    log_prefix: str,
) -> dict[str, object]:
    """Materialize per-run BM25 posting weights into the local DuckDB cache."""

    started = time.perf_counter()
    for relation in ("postings", "lexicon", "sentence_stats"):
        if not source_relation_exists(con, relation):
            raise SystemExit(f"Cannot cache BM25 postings locally; missing source relation: {relation}")

    sources = posting_partition_sources(index_dir)
    source_bytes = sum(path.stat().st_size for _, path in sources)
    average_length = average_indexed_sentence_length(con)
    print(
        f"{log_prefix} cache materializing "
        f"relation=bm25_postings source_partitions={len(sources)} "
        f"source_gb={source_bytes / (1024 ** 3):.2f} k1={float(k1)} b={float(b)} "
        f"average_length={average_length:.6f} order=partition_id,term,sentence_id",
        flush=True,
    )
    con.execute(
        """
        CREATE TABLE bm25_postings (
            term VARCHAR,
            sentence_id VARCHAR,
            doc_id VARCHAR,
            partition_id VARCHAR,
            bm25_unit DOUBLE
        )
        """
    )
    for source_number, (partition_id, source) in enumerate(sources, start=1):
        con.execute(
            f"""
            INSERT INTO bm25_postings
            SELECT
                term,
                sentence_id,
                doc_id,
                {duckdb_string(str(partition_id))} AS partition_id,
                ({bm25_unit_score_sql(k1, b, average_length)})::DOUBLE AS bm25_unit
            FROM (
                SELECT
                    p.term::VARCHAR AS term,
                    p.sentence_id::VARCHAR AS sentence_id,
                    p.doc_id::VARCHAR AS doc_id,
                    p.tf::DOUBLE AS tf,
                    l.bm25_idf::DOUBLE AS idf,
                    ss.token_count::DOUBLE AS token_count
                FROM read_parquet({duckdb_string(str(source))}, hive_partitioning = false) p
                JOIN lexicon l ON p.term = l.term
                JOIN sentence_stats ss ON p.sentence_id = ss.sentence_id
                WHERE l.partition_id = {int(partition_id)}
            ) enriched
            ORDER BY term, sentence_id
            """
        )
        if source_number == 1 or source_number % 8 == 0 or source_number == len(sources):
            print(
                f"{log_prefix} cache materializing "
                f"relation=bm25_postings partitions={source_number}/{len(sources)} "
                f"seconds={time.perf_counter() - started:.3f}",
                flush=True,
            )
    row_count = con.execute("SELECT COUNT(*) FROM bm25_postings").fetchone()[0]
    elapsed_seconds = round(time.perf_counter() - started, 3)
    print(
        f"{log_prefix} cache materialized "
        f"relation=bm25_postings rows={int(row_count)} seconds={elapsed_seconds:.3f}",
        flush=True,
    )
    return {
        "posting_cache_relation": "bm25_postings",
        "posting_cache_layout": "partitioned_duckdb_table",
        "posting_cache_order": "partition_id,term,sentence_id",
        "posting_partitions": len(sources),
        "source_posting_gb": round(source_bytes / (1024 ** 3), 3),
        "posting_rows": int(row_count),
        "bm25_postings_enabled": True,
        "bm25_k1": float(k1),
        "bm25_b": float(b),
        "bm25_average_indexed_sentence_length": average_length,
        "bm25_postings_elapsed_seconds": elapsed_seconds,
    }


def create_cached_index_connection(
    duckdb: Any,
    source_duckdb: Path,
    *,
    cache_mode: str,
    cache_dir: Path,
    duckdb_threads: int | None,
    memory_limit: str | None,
    log_prefix: str,
    bm25_k1: float | None = None,
    bm25_b: float | None = None,
) -> tuple[Any, dict[str, object]]:
    """Create a local cache catalog for tracing and return its connection."""

    started = time.perf_counter()
    source_probe = duckdb.connect(str(source_duckdb), read_only=True)
    try:
        source_index_dir = index_output_dir(source_probe)
    finally:
        source_probe.close()
    if source_index_dir is None:
        raise SystemExit("Cannot cache index locally because index_metadata.output_dir is missing.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = cache_dir / "duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    cache_duckdb = cache_dir / "trace_index_cache.duckdb"
    if cache_duckdb.exists():
        cache_duckdb.unlink()

    con = duckdb.connect(str(cache_duckdb))
    configure_duckdb(con, duckdb_threads, memory_limit, temp_dir)
    cache_storage_info = configure_cache_storage(con, log_prefix=log_prefix)
    con.execute(f"ATTACH {duckdb_string(str(source_duckdb))} AS source_index (READ_ONLY)")

    print(f"{log_prefix} cache start mode={cache_mode} dir={cache_dir}", flush=True)
    cache_relation_sql = {
        "collection_stats": "SELECT * FROM source_index.collection_stats",
        "lexicon": "SELECT * FROM source_index.lexicon ORDER BY term",
        "term_kgrams": "SELECT * FROM source_index.term_kgrams ORDER BY k, gram, term",
        "sentence_stats": "SELECT * FROM source_index.sentence_stats ORDER BY sentence_id",
    }
    for relation, source_sql in cache_relation_sql.items():
        if not source_relation_exists(con, relation):
            raise SystemExit(f"Cannot cache index locally; missing source relation: {relation}")
        relation_started = time.perf_counter()
        con.execute(f"CREATE TABLE {relation} AS {source_sql}")
        print(
            f"{log_prefix} cache materialized "
            f"relation={relation} seconds={time.perf_counter() - relation_started:.3f}",
            flush=True,
        )

    if bm25_k1 is None or bm25_b is None:
        posting_cache_info = materialize_postings(con, source_index_dir, log_prefix=log_prefix)
    else:
        posting_cache_info = materialize_bm25_postings(
            con,
            source_index_dir,
            k1=bm25_k1,
            b=bm25_b,
            log_prefix=log_prefix,
        )
    con.execute("CREATE TABLE index_metadata AS SELECT * FROM source_index.index_metadata")
    con.execute("UPDATE index_metadata SET output_dir = ?", [str(cache_dir)])

    metadata_relations = ("sentences", "document_provenance")
    for relation in metadata_relations:
        if not source_relation_exists(con, relation):
            continue
        relation_started = time.perf_counter()
        if cache_mode == "all":
            order_column = "sentence_id" if relation == "sentences" else "doc_id"
            con.execute(
                f"CREATE TABLE {relation} AS "
                f"SELECT * FROM source_index.{relation} ORDER BY {order_column}"
            )
            action = "materialized"
        else:
            con.execute(f"CREATE TEMP VIEW {relation} AS SELECT * FROM source_index.{relation}")
            action = "attached_view"
        print(
            f"{log_prefix} cache metadata "
            f"relation={relation} action={action} seconds={time.perf_counter() - relation_started:.3f}",
            flush=True,
        )

    cache_info: dict[str, object] = {
        "mode": cache_mode,
        "cache_dir": str(cache_dir),
        "cache_duckdb": str(cache_duckdb),
        "source_duckdb": str(source_duckdb),
        "source_index_dir": str(source_index_dir),
        "cache_storage": cache_storage_info,
        **posting_cache_info,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    print(
        f"{log_prefix} cache ready "
        f"mode={cache_mode} elapsed_seconds={cache_info['elapsed_seconds']}",
        flush=True,
    )
    return con, cache_info
