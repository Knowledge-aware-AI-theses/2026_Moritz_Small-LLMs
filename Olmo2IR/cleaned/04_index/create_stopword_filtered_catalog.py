#!/usr/bin/env python
"""Create a stopword-filtered DuckDB catalog over an existing index."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, INDEX_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_index
from olmo2ir.stopwords import STOPWORDS, STOPWORD_SOURCE

FILTERED_INDEX_VERSION = "sentence-unigram-v1-stopword-filtered"
DEFAULT_OUTPUT_NAME = "index_stopword_filtered.duckdb"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a sibling DuckDB catalog that filters spaCy English stopwords "
            "from an existing stage-04 Parquet index."
        )
    )
    parser.add_argument("--index", required=True, help="Existing index directory or index.duckdb path.")
    parser.add_argument(
        "--output-duckdb",
        help=f"Filtered catalog path. Defaults to <index-dir>/{DEFAULT_OUTPUT_NAME}.",
    )
    parser.add_argument("--duckdb-threads", type=int)
    parser.add_argument("--memory-limit", help="Optional DuckDB memory limit, such as 64GB.")
    parser.add_argument(
        "--write-document-stats",
        action="store_true",
        help="Also materialize filtered document_stats. Tracing does not need this.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing filtered DuckDB catalog at --output-duckdb.",
    )
    return parser.parse_args()


def resolve_index_paths(index: str, output_duckdb: str | None) -> tuple[Path, Path, Path]:
    source = Path(index).expanduser().resolve()
    if source.is_dir():
        index_dir = source
        source_duckdb = index_dir / "index.duckdb"
    else:
        source_duckdb = source
        index_dir = source.parent
    output_path = (
        Path(output_duckdb).expanduser().resolve()
        if output_duckdb
        else index_dir / DEFAULT_OUTPUT_NAME
    )
    if output_path == source_duckdb:
        raise SystemExit("Refusing to overwrite the source index catalog; choose a separate --output-duckdb.")
    return index_dir, source_duckdb, output_path


def require_paths(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit("Missing required index artifact(s): " + ", ".join(missing))


def read_subcorpus_dirs(index_dir: Path, source_duckdb: Path) -> list[Path]:
    manifest_path = index_dir / "manifest.json"
    if manifest_path.exists():
        manifest = build_index.read_json(manifest_path) or {}
        values = manifest.get("subcorpora", [])
        if values:
            return [Path(value).expanduser().resolve() for value in values]

    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("DuckDB is required to read index_metadata.") from exc

    con = duckdb.connect(str(source_duckdb), read_only=True)
    try:
        row = con.execute("SELECT subcorpus_dirs FROM index_metadata LIMIT 1").fetchone()
    finally:
        con.close()
    if not row or not row[0]:
        raise SystemExit(
            "Could not recover subcorpus directories from manifest.json or index_metadata."
        )
    return [Path(value).expanduser().resolve() for value in json.loads(row[0])]


def filtered_postings_sql(posting_paths: list[Path]) -> str:
    return f"""
        SELECT
            p.term::VARCHAR AS term,
            p.sentence_id::VARCHAR AS sentence_id,
            p.doc_id::VARCHAR AS doc_id,
            p.tf::UBIGINT AS tf
        FROM read_parquet(
            {build_index.duckdb_string_list(str(path) for path in posting_paths)},
            hive_partitioning = false
        ) p
        LEFT JOIN stopwords sw ON p.term = sw.term
        WHERE sw.term IS NULL
    """


def insert_stopwords(con: Any) -> None:
    con.execute("CREATE OR REPLACE TABLE stopwords(term VARCHAR PRIMARY KEY)")
    rows = [(term,) for term in sorted(STOPWORDS)]
    if rows:
        con.executemany("INSERT INTO stopwords VALUES (?)", rows)


def create_filtered_sentence_stats(con: Any, posting_paths: list[Path]) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE sentence_stats AS
        SELECT
            sentence_id,
            any_value(doc_id) AS doc_id,
            SUM(tf)::UBIGINT AS token_count,
            COUNT(*)::UBIGINT AS unique_terms
        FROM ({filtered_postings_sql(posting_paths)})
        GROUP BY sentence_id
        ORDER BY sentence_id
        """
    )


def create_filtered_document_stats(con: Any, posting_paths: list[Path]) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE document_stats AS
        SELECT
            doc_id,
            SUM(tf)::UBIGINT AS token_count,
            COUNT(DISTINCT sentence_id)::UBIGINT AS indexed_sentence_count,
            COUNT(*)::UBIGINT AS posting_rows
        FROM ({filtered_postings_sql(posting_paths)})
        GROUP BY doc_id
        ORDER BY doc_id
        """
    )


def filtered_collection_counts(
    con: Any,
    index_dir: Path,
    posting_paths: list[Path],
    sentence_paths: list[Path],
    document_paths: list[Path],
) -> dict[str, int | float]:
    filtered_postings = filtered_postings_sql(posting_paths)
    posting_counts = con.execute(
        f"""
        SELECT
            COUNT(*)::UBIGINT AS posting_rows,
            COALESCE(SUM(tf), 0)::UBIGINT AS total_term_frequency,
            COUNT(DISTINCT sentence_id)::UBIGINT AS indexed_sentence_count,
            COUNT(DISTINCT doc_id)::UBIGINT AS indexed_document_count
        FROM ({filtered_postings})
        """
    ).fetchone()
    vocabulary_size = con.execute(
        f"""
        SELECT COUNT(*)::UBIGINT
        FROM read_parquet({build_index.duckdb_string(str(index_dir / 'lexicon.parquet'))}) l
        LEFT JOIN stopwords sw ON l.term = sw.term
        WHERE sw.term IS NULL
        """
    ).fetchone()[0]
    term_kgram_rows = con.execute(
        f"""
        SELECT COUNT(*)::UBIGINT
        FROM read_parquet({build_index.duckdb_string(str(index_dir / 'term_kgrams.parquet'))}) tk
        LEFT JOIN stopwords sw ON tk.term = sw.term
        WHERE sw.term IS NULL
        """
    ).fetchone()[0]
    sentence_count = build_index.parquet_row_count(con, sentence_paths)
    document_count = build_index.parquet_row_count(con, document_paths)
    total_term_frequency = int(posting_counts[1])
    indexed_sentence_count = int(posting_counts[2])
    return {
        "sentence_count": int(sentence_count),
        "document_count": int(document_count),
        "indexed_sentence_count": indexed_sentence_count,
        "indexed_document_count": int(posting_counts[3]),
        "posting_rows": int(posting_counts[0]),
        "total_term_frequency": total_term_frequency,
        "vocabulary_size": int(vocabulary_size),
        "term_kgram_rows": int(term_kgram_rows),
        "average_indexed_sentence_length": (
            total_term_frequency / indexed_sentence_count if indexed_sentence_count else 0.0
        ),
    }


def create_collection_stats(
    con: Any,
    source_stats: dict[str, Any],
    counts: dict[str, int | float],
    source_duckdb: Path,
) -> dict[str, Any]:
    stats = {
        **source_stats,
        **counts,
        "index_version": FILTERED_INDEX_VERSION,
        "stopword_filter": {
            "enabled": True,
            "source": STOPWORD_SOURCE,
            "stopword_count": len(STOPWORDS),
            "source_index": str(source_duckdb),
        },
        "completed_at": build_index.utc_now(),
    }
    con.execute(
        """
        CREATE OR REPLACE TABLE collection_stats AS
        SELECT
            ? AS index_version,
            ?::UINTEGER AS partition_count,
            ?::UINTEGER AS kgram_size,
            ?::UBIGINT AS sentence_count,
            ?::UBIGINT AS document_count,
            ?::UBIGINT AS indexed_sentence_count,
            ?::UBIGINT AS indexed_document_count,
            ?::UBIGINT AS posting_rows,
            ?::UBIGINT AS total_term_frequency,
            ?::UBIGINT AS vocabulary_size,
            ?::UBIGINT AS term_kgram_rows,
            ?::DOUBLE AS average_indexed_sentence_length,
            true AS stopword_filter_enabled,
            ? AS stopword_filter_source,
            ?::UBIGINT AS stopword_count,
            ? AS source_index,
            ? AS completed_at
        """,
        [
            FILTERED_INDEX_VERSION,
            int(source_stats.get("partition_count", 0)),
            int(source_stats.get("kgram_size", 0)),
            int(counts["sentence_count"]),
            int(counts["document_count"]),
            int(counts["indexed_sentence_count"]),
            int(counts["indexed_document_count"]),
            int(counts["posting_rows"]),
            int(counts["total_term_frequency"]),
            int(counts["vocabulary_size"]),
            int(counts["term_kgram_rows"]),
            float(counts["average_indexed_sentence_length"]),
            STOPWORD_SOURCE,
            len(STOPWORDS),
            str(source_duckdb),
            stats["completed_at"],
        ],
    )
    return stats


def create_filtered_views(
    con: Any,
    index_dir: Path,
    posting_paths: list[Path],
    sentence_paths: list[Path],
    document_paths: list[Path],
    partition_count: int,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE VIEW lexicon AS
        SELECT
            l.term,
            l.collection_frequency,
            l.sentence_frequency,
            l.document_frequency,
            ln(((SELECT indexed_sentence_count FROM collection_stats LIMIT 1) - l.sentence_frequency + 0.5)
                / (l.sentence_frequency + 0.5) + 1.0) AS bm25_idf,
            l.partition_id
        FROM read_parquet({build_index.duckdb_string(str(index_dir / 'lexicon.parquet'))}) l
        LEFT JOIN stopwords sw ON l.term = sw.term
        WHERE sw.term IS NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW term_kgrams AS
        SELECT tk.*
        FROM read_parquet({build_index.duckdb_string(str(index_dir / 'term_kgrams.parquet'))}) tk
        LEFT JOIN stopwords sw ON tk.term = sw.term
        WHERE sw.term IS NULL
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
            CAST(hash(term) % {int(partition_count)} AS UINTEGER) AS partition_id
        FROM ({filtered_postings_sql(posting_paths)})
        """
    )
    if sentence_paths:
        con.execute(
            f"""
            CREATE OR REPLACE VIEW sentences AS
            SELECT * FROM read_parquet(
                {build_index.duckdb_string_list(str(path) for path in sentence_paths)},
                union_by_name = true
            )
            """
        )
    if document_paths:
        con.execute(
            f"""
            CREATE OR REPLACE VIEW documents AS
            SELECT * FROM read_parquet(
                {build_index.duckdb_string_list(str(path) for path in document_paths)},
                union_by_name = true
            )
            """
        )
        build_index.create_document_provenance_view(con)


def create_metadata(
    con: Any,
    source_duckdb: Path,
    output_duckdb: Path,
    index_dir: Path,
    subcorpus_dirs: list[Path],
) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE index_metadata AS
        SELECT
            ? AS index_version,
            ? AS duckdb_path,
            ? AS output_dir,
            ? AS subcorpus_dirs,
            ? AS source_index,
            ? AS stopword_source,
            ? AS stopword_count,
            ? AS created_at
        """,
        [
            FILTERED_INDEX_VERSION,
            str(output_duckdb),
            str(index_dir),
            json.dumps([str(path) for path in subcorpus_dirs], sort_keys=True),
            str(source_duckdb),
            STOPWORD_SOURCE,
            len(STOPWORDS),
            build_index.utc_now(),
        ],
    )


def create_stopword_filtered_catalog(
    index_dir: Path,
    source_duckdb: Path,
    output_duckdb: Path,
    duckdb_threads: int | None = None,
    memory_limit: str | None = None,
    write_document_stats: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    require_paths(
        [
            source_duckdb,
            index_dir / "collection_stats.json",
            index_dir / "lexicon.parquet",
            index_dir / "term_kgrams.parquet",
        ]
    )
    posting_paths = sorted((index_dir / "postings").glob("partition_id=*/postings.parquet"))
    if not posting_paths:
        raise SystemExit(f"No finalized posting partitions found under {index_dir / 'postings'}")
    if output_duckdb.exists():
        if not force:
            raise SystemExit(f"Filtered catalog already exists: {output_duckdb}. Pass --force to replace it.")
        output_duckdb.unlink()

    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("DuckDB is required to create the stopword-filtered catalog.") from exc

    subcorpus_dirs = read_subcorpus_dirs(index_dir, source_duckdb)
    sentence_paths = build_index.discover_subcorpus_files(subcorpus_dirs, "sentences")
    document_paths = build_index.discover_subcorpus_files(subcorpus_dirs, "documents")
    source_stats = build_index.read_json(index_dir / "collection_stats.json") or {}
    partition_count = int(source_stats.get("partition_count", 0))
    if partition_count <= 0:
        raise SystemExit("collection_stats.json is missing a positive partition_count.")

    started = time.perf_counter()
    output_duckdb.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(output_duckdb))
    build_index.configure_duckdb(con, duckdb_threads, memory_limit)
    insert_stopwords(con)
    create_filtered_sentence_stats(con, posting_paths)
    if write_document_stats:
        create_filtered_document_stats(con, posting_paths)
    counts = filtered_collection_counts(con, index_dir, posting_paths, sentence_paths, document_paths)
    filtered_stats = create_collection_stats(con, source_stats, counts, source_duckdb)
    create_filtered_views(con, index_dir, posting_paths, sentence_paths, document_paths, partition_count)
    create_metadata(con, source_duckdb, output_duckdb, index_dir, subcorpus_dirs)
    con.close()

    manifest = {
        "index_version": FILTERED_INDEX_VERSION,
        "source_index": str(source_duckdb),
        "duckdb": str(output_duckdb),
        "index_dir": str(index_dir),
        "subcorpora": [str(path) for path in subcorpus_dirs],
        "stopword_filter": {
            "enabled": True,
            "source": STOPWORD_SOURCE,
            "stopword_count": len(STOPWORDS),
        },
        "optional_artifacts": {
            "document_stats": bool(write_document_stats),
        },
        "posting_partitions": len(posting_paths),
        "stats": filtered_stats,
        "created_at": build_index.utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    build_index.atomic_write_json(
        output_duckdb.with_suffix(output_duckdb.suffix + ".manifest.json"),
        manifest,
    )
    return manifest


def main() -> None:
    args = parse_args()
    index_dir, source_duckdb, output_duckdb = resolve_index_paths(args.index, args.output_duckdb)
    manifest = create_stopword_filtered_catalog(
        index_dir=index_dir,
        source_duckdb=source_duckdb,
        output_duckdb=output_duckdb,
        duckdb_threads=args.duckdb_threads,
        memory_limit=args.memory_limit,
        write_document_stats=args.write_document_stats,
        force=args.force,
    )
    print(
        f"Wrote stopword-filtered catalog to {manifest['duckdb']} "
        f"with {manifest['stats']['vocabulary_size']} terms and "
        f"{manifest['stats']['posting_rows']} postings.",
        flush=True,
    )


if __name__ == "__main__":
    main()
