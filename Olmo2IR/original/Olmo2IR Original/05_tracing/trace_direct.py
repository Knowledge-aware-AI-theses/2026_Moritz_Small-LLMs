#!/usr/bin/env python3
"""Run BM25 top-k tracing from precomputed query k-gram rows."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TRACING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRACING_DIR.parent
for path in (PROJECT_ROOT, TRACING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lexical_search import (
    configure_duckdb,
    rank_sentence_batch_by_bm25,
    rank_sentences_by_bm25,
    resolve_duckdb_path,
    resolve_query_batch_terms,
    resolved_term_counts,
)
from tracing_cache import create_cached_index_connection, default_cache_dir
from tracing_common import (
    DEFAULT_KGRAM_SIZE,
    DEFAULT_OUTPUT_ROOT,
    TRACE_VERSION,
    candidate_payload,
    query_context,
    read_jsonl,
    write_json,
)


def completed_query_ids(path: Path) -> set[str]:
    """Return completed query ids from an existing trace JSONL."""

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


def count_jsonl_rows(path: Path) -> int:
    """Count non-empty JSONL rows in an existing file."""

    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def resolved_sentence_frequency(matches: list[dict[str, object]]) -> int:
    """Return the summed sentence frequency for unique resolved terms."""

    by_term: dict[str, int] = {}
    for match in matches:
        term = str(match.get("matched_term", ""))
        if term and term not in by_term:
            by_term[term] = int(match.get("sentence_frequency") or 0)
    return sum(by_term.values())


def resolved_partition_count(matches: list[dict[str, object]]) -> int:
    """Return how many posting partitions are touched by resolved matches."""

    partition_ids = {
        int(match["partition_id"])
        for match in matches
        if match.get("partition_id") is not None
    }
    return len(partition_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BM25 sentence tracing with configurable query-term resolution.")
    parser.add_argument("--index", required=True, help="Index directory or index.duckdb path.")
    parser.add_argument(
        "--representations-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "kgram_representations"),
        help="Directory produced by precompute_kgram_representations.py.",
    )
    parser.add_argument("--representations", help="Explicit query representation JSONL path.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "direct_traces"),
        help="Directory for direct trace outputs.",
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument(
        "--term-resolver",
        choices=("kgram", "exact"),
        default="kgram",
        help="Use best k-gram matches for query-token to indexed-term selection, or exact for an exact-match baseline.",
    )
    parser.add_argument("--kgram-size", type=int, default=DEFAULT_KGRAM_SIZE)
    parser.add_argument(
        "--candidate-score-mode",
        "--score-mode",
        dest="candidate_score_mode",
        choices=("jaccard", "edit", "max", "mean"),
        default="jaccard",
        help="Score used only to select k-gram candidate terms before BM25 scoring.",
    )
    parser.add_argument(
        "--candidate-selection-mode",
        choices=("best", "fraction"),
        default="best",
        help="Keep only the best k-gram match per query token, or a fraction of sorted candidates.",
    )
    parser.add_argument(
        "--candidate-selection-cutoff",
        type=float,
        default=1.0,
        help=(
            "Fraction of sorted k-gram vocabulary-term candidates to keep per query token "
            "when --candidate-selection-mode fraction."
        ),
    )
    parser.add_argument(
        "--min-kgram-term-length",
        "--min-fuzzy-term-length",
        dest="min_kgram_term_length",
        type=int,
        default=1,
        help="Minimum normalized query-token length eligible for k-gram term expansion.",
    )
    parser.add_argument("--max-edit-distance", type=int, default=2)
    parser.add_argument("--duckdb-threads", type=int)
    parser.add_argument("--memory-limit", help="Optional DuckDB memory limit, such as 100GB.")
    parser.add_argument(
        "--cache-index",
        choices=("none", "lookup", "all"),
        default="none",
        help=(
            "Build a per-job local DuckDB cache before tracing. 'lookup' materializes "
            "postings plus lookup/stat tables; 'all' also materializes sentence/provenance metadata."
        ),
    )
    parser.add_argument(
        "--cache-bm25-postings",
        action="store_true",
        help=(
            "Precompute per-posting BM25 weights in the local cache. This can speed up scoring, "
            "but it needs substantially more cache-build memory than raw cached postings."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        help=(
            "Directory for the local trace cache. Defaults to OLMO2IR_TRACE_CACHE_DIR, "
            "then SLURM_TMPDIR/TMPDIR."
        ),
    )
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--timing-every",
        type=int,
        default=1,
        help="Print per-query timing every N processed query sentences. Defaults to every query.",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=1,
        help="Number of resolved query sentences to score in one BM25 SQL query.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to existing trace outputs and skip query ids already present in the sentence trace JSONL.",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")
    if args.kgram_size <= 0:
        raise SystemExit("--kgram-size must be positive.")
    if not 0.0 <= args.candidate_selection_cutoff <= 1.0:
        raise SystemExit("--candidate-selection-cutoff must be between 0 and 1.")
    if args.min_kgram_term_length <= 0:
        raise SystemExit("--min-kgram-term-length must be positive.")
    if args.max_edit_distance < 0:
        raise SystemExit("--max-edit-distance must be non-negative.")
    if args.progress_every <= 0:
        raise SystemExit("--progress-every must be positive.")
    if args.timing_every <= 0:
        raise SystemExit("--timing-every must be positive.")
    if args.query_batch_size <= 0:
        raise SystemExit("--query-batch-size must be positive.")

    if args.representations:
        representations_path = Path(args.representations).expanduser().resolve()
    else:
        representations_dir = Path(args.representations_dir).expanduser().resolve()
        representations_path = representations_dir / "kgram_representations.jsonl"
        exact_fallback_path = representations_dir / "tfidf_representations.jsonl"
        if (
            args.term_resolver == "exact"
            and not representations_path.exists()
            and exact_fallback_path.exists()
        ):
            representations_path = exact_fallback_path
    if not representations_path.exists():
        raise SystemExit(f"Query representations not found: {representations_path}")

    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("DuckDB is required for direct tracing.") from exc

    duckdb_path = resolve_duckdb_path(Path(args.index))
    cache_info: dict[str, object] | None = None
    if args.cache_index == "none":
        con = duckdb.connect(str(duckdb_path), read_only=True)
        configure_duckdb(con, args.duckdb_threads, args.memory_limit)
    else:
        con, cache_info = create_cached_index_connection(
            duckdb,
            duckdb_path,
            cache_mode=args.cache_index,
            cache_dir=Path(args.cache_dir).expanduser().resolve() if args.cache_dir else default_cache_dir("direct"),
            duckdb_threads=args.duckdb_threads,
            memory_limit=args.memory_limit,
            log_prefix="[direct-trace]",
            bm25_k1=args.k1 if args.cache_bm25_postings else None,
            bm25_b=args.b if args.cache_bm25_postings else None,
        )
    print(
        "[direct-trace] start "
        f"index={duckdb_path} representations={representations_path} top_k={args.top_k} "
        f"duckdb_threads={args.duckdb_threads or 'default'} "
        f"memory_limit={args.memory_limit or 'default'} cache_index={args.cache_index} "
        f"cache_bm25_postings={args.cache_bm25_postings} "
        f"query_batch_size={args.query_batch_size}",
        flush=True,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "direct_sentence_traces.jsonl"
    candidate_path = output_dir / "direct_candidate_hits.jsonl"

    query_count = 0
    processed_count = 0
    skipped_count = 0
    completed_ids = completed_query_ids(trace_path) if args.resume else set()
    hit_count = count_jsonl_rows(candidate_path) if args.resume else 0
    output_mode = "a" if args.resume else "w"
    if args.resume:
        print(
            "[direct-trace] resume "
            f"completed_queries={len(completed_ids)} existing_candidate_hits={hit_count}",
            flush=True,
        )

    pending_queries = []

    def score_batch(batch: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
        score_started = time.perf_counter()
        if len(batch) == 1:
            item = batch[0]
            hits_by_query = {
                str(item["query_id"]): rank_sentences_by_bm25(
                    con,
                    str(item["query_id"]),
                    str(item["query_text"]),
                    item["term_counts"],
                    item["resolved_counts"],
                    args.top_k,
                    args.k1,
                    args.b,
                )
            }
        else:
            hits_by_query = rank_sentence_batch_by_bm25(
                con,
                batch,
                args.top_k,
                args.k1,
                args.b,
            )
        score_seconds = time.perf_counter() - score_started
        average_score_seconds = score_seconds / max(len(batch), 1)
        for item in batch:
            item["bm25_seconds"] = average_score_seconds
            item["bm25_batch_seconds"] = score_seconds
            item["bm25_batch_queries"] = len(batch)
        return hits_by_query

    def score_batch_with_fallback(batch: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
        try:
            return score_batch(batch)
        except Exception as exc:
            if len(batch) <= 1:
                print(
                    "[direct-trace] failed batch "
                    f"first_query_number={batch[0]['seen_number']} "
                    f"last_query_number={batch[-1]['seen_number']} "
                    f"batch_queries={len(batch)} "
                    f"query_sentence_ids={','.join(str(item['query_id']) for item in batch[:10])}",
                    file=sys.stderr,
                    flush=True,
                )
                raise
            split_index = max(1, len(batch) // 2)
            print(
                "[direct-trace] retry split batch "
                f"first_query_number={batch[0]['seen_number']} "
                f"last_query_number={batch[-1]['seen_number']} "
                f"batch_queries={len(batch)} split={split_index}+{len(batch) - split_index} "
                f"error_type={type(exc).__name__} error={str(exc).splitlines()[0]}",
                file=sys.stderr,
                flush=True,
            )
            hits_by_query = score_batch_with_fallback(batch[:split_index])
            hits_by_query.update(score_batch_with_fallback(batch[split_index:]))
            return hits_by_query

    def flush_pending_batch() -> None:
        nonlocal hit_count, pending_queries, processed_count
        if not pending_queries:
            return
        batch = pending_queries
        pending_queries = []
        try:
            resolve_started = time.perf_counter()
            resolved_matches_by_query = resolve_query_batch_terms(
                con,
                batch,
                strategy=args.term_resolver,
                candidate_selection_mode=args.candidate_selection_mode,
                candidate_selection_cutoff=args.candidate_selection_cutoff,
                candidate_score_mode=args.candidate_score_mode,
                min_query_term_length=args.min_kgram_term_length,
                max_edit_distance=args.max_edit_distance,
            )
            resolve_seconds = time.perf_counter() - resolve_started
            average_resolve_seconds = resolve_seconds / max(len(batch), 1)
            for item in batch:
                resolved_matches = resolved_matches_by_query.get(item["query_id"], [])
                # K-gram scores choose which indexed terms enter the query. BM25
                # scores those selected terms with their normal query frequencies.
                resolved_terms = resolved_term_counts(resolved_matches, weight_by_score=False)
                item["resolved_counts"] = resolved_terms
                item["resolved_sentence_frequency"] = resolved_sentence_frequency(resolved_matches)
                item["resolved_partitions"] = resolved_partition_count(resolved_matches)
                item["resolve_seconds"] = average_resolve_seconds
                item["resolve_batch_seconds"] = resolve_seconds
        except Exception:
            print(
                "[direct-trace] failed resolve batch "
                f"first_query_number={batch[0]['seen_number']} "
                f"last_query_number={batch[-1]['seen_number']} "
                f"batch_queries={len(batch)} "
                f"query_sentence_ids={','.join(str(item['query_id']) for item in batch[:10])}",
                file=sys.stderr,
                flush=True,
            )
            raise

        hits_by_query = score_batch_with_fallback(batch)
        for item in batch:
            query_id = str(item["query_id"])
            hits = hits_by_query.get(query_id, [])
            candidates = [candidate_payload(hit) for hit in hits]
            context = query_context(item["row"])
            hit_count += len(candidates)
            processed_count += 1
            for candidate in candidates:
                candidate_file.write(
                    json.dumps(
                        {
                            **context,
                            "method": "direct",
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
                        "matches": {"direct": candidates},
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            if processed_count % args.timing_every == 0:
                print(
                    "[direct-trace] query "
                    f"seen={item['seen_number']} processed={processed_count} skipped={skipped_count} "
                    f"query_sentence_id={query_id} query_terms={len(item['term_counts'])} "
                    f"resolved_terms={len(item['resolved_counts'])} "
                    f"resolved_partitions={item['resolved_partitions']} "
                    f"resolved_sentence_frequency={item['resolved_sentence_frequency']} "
                    f"resolve_seconds={item['resolve_seconds']:.3f} "
                    f"resolve_batch_seconds={item['resolve_batch_seconds']:.3f} "
                    f"bm25_seconds={item['bm25_seconds']:.3f} "
                    f"bm25_batch_seconds={item['bm25_batch_seconds']:.3f} "
                    f"batch_queries={item['bm25_batch_queries']} "
                    f"hits={len(candidates)} total_hits={hit_count}",
                    flush=True,
                )
            if item["seen_number"] % args.progress_every == 0:
                print(
                    f"[direct-trace] seen {item['seen_number']} query sentences processed={processed_count} "
                    f"skipped={skipped_count} hits={hit_count}",
                    flush=True,
                )
        candidate_file.flush()
        trace_file.flush()

    with trace_path.open(output_mode, encoding="utf-8") as trace_file, candidate_path.open(
        output_mode,
        encoding="utf-8",
    ) as candidate_file:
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
            if args.term_resolver == "kgram":
                term_kgrams = {
                    str(item["term"]): [str(gram) for gram in item.get("kgrams", [])]
                    for item in row.get("term_kgrams", [])
                    if isinstance(item, dict) and item.get("term") is not None
                }
                if term_counts and not term_kgrams:
                    raise SystemExit(
                        "K-gram term resolution requires rows with term_kgrams. "
                        "Use precompute_kgram_representations.py or pass --term-resolver exact."
                    )
            else:
                term_kgrams = {}
            pending_queries.append(
                {
                    "row": row,
                    "seen_number": query_count,
                    "query_id": query_id,
                    "query_text": row["query_text"],
                    "term_counts": term_counts,
                    "query_term_kgrams": term_kgrams,
                    "kgram_size": int(row.get("kgram_size", args.kgram_size)),
                }
            )
            if len(pending_queries) >= args.query_batch_size:
                flush_pending_batch()
        flush_pending_batch()

    con.close()
    write_json(
        output_dir / "manifest.json",
        {
            "trace_version": TRACE_VERSION,
            "method": "direct",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "index": str(Path(args.index).expanduser().resolve()),
            "duckdb": str(duckdb_path),
            "duckdb_settings": {
                "threads": args.duckdb_threads,
                "memory_limit": args.memory_limit,
            },
            "cache_index": cache_info or {"mode": "none"},
            "representations": str(representations_path),
            "term_resolver": {
                "strategy": args.term_resolver,
                "kgram_size": args.kgram_size if args.term_resolver == "kgram" else None,
                "candidate_score_mode": args.candidate_score_mode if args.term_resolver == "kgram" else None,
                "candidate_selection_mode": (
                    args.candidate_selection_mode if args.term_resolver == "kgram" else None
                ),
                "candidate_selection_cutoff": (
                    args.candidate_selection_cutoff
                    if args.term_resolver == "kgram" and args.candidate_selection_mode == "fraction"
                    else None
                ),
                "min_kgram_term_length": args.min_kgram_term_length if args.term_resolver == "kgram" else None,
                "max_edit_distance": args.max_edit_distance if args.term_resolver == "kgram" else None,
                "bm25_query_term_weighting": "query_tf_only",
            },
            "top_k": args.top_k,
            "bm25": {
                "k1": args.k1,
                "b": args.b,
                "cache_bm25_postings": bool(args.cache_bm25_postings),
            },
            "resume": bool(args.resume),
            "timing_every": args.timing_every,
            "query_batch_size": args.query_batch_size,
            "query_count": query_count,
            "processed_query_count": processed_count,
            "skipped_query_count": skipped_count,
            "candidate_hit_count": hit_count,
            "outputs": {
                "sentence_traces": str(trace_path),
                "candidate_hits": str(candidate_path),
            },
        },
    )
    print(
        f"Wrote direct sentence traces to {trace_path} "
        f"seen={query_count} processed={processed_count} skipped={skipped_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
