#!/usr/bin/env python3
"""Run fuzzy k-gram top-k tracing from precomputed query k-gram rows."""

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
    rank_sentences_by_term_similarity,
    resolve_duckdb_path,
    resolve_query_terms,
)
from tracing_cache import create_cached_index_connection, default_cache_dir
from tracing_common import DEFAULT_OUTPUT_ROOT, TRACE_VERSION, candidate_payload, query_context, read_jsonl, write_json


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
    parser = argparse.ArgumentParser(description="Run fuzzy lexical sentence tracing.")
    parser.add_argument("--index", required=True, help="Index directory or index.duckdb path.")
    parser.add_argument(
        "--representations-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "kgram_representations"),
        help="Directory produced by precompute_kgram_representations.py.",
    )
    parser.add_argument("--representations", help="Explicit kgram_representations.jsonl path.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "fuzzy_traces"),
        help="Directory for fuzzy trace outputs.",
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument(
        "--candidate-score-mode",
        "--score-mode",
        dest="candidate_score_mode",
        choices=("jaccard", "edit", "max", "mean"),
        default="jaccard",
        help="Score used to order query-token to vocabulary-term candidates before cutoff.",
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
            "Fraction of sorted vocabulary-term candidates to keep per query token "
            "when --candidate-selection-mode fraction."
        ),
    )
    parser.add_argument(
        "--sentence-score-mode",
        choices=("jaccard", "overlap"),
        default="jaccard",
        help="Score used to rank candidate sentences after term resolution.",
    )
    parser.add_argument("--min-fuzzy-term-length", type=int, default=1)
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
    args = parser.parse_args()

    started = time.perf_counter()
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")
    if args.max_edit_distance < 0:
        raise SystemExit("--max-edit-distance must be non-negative.")
    if args.min_fuzzy_term_length <= 0:
        raise SystemExit("--min-fuzzy-term-length must be positive.")
    if not 0.0 <= args.candidate_selection_cutoff <= 1.0:
        raise SystemExit("--candidate-selection-cutoff must be between 0 and 1.")
    if args.progress_every <= 0:
        raise SystemExit("--progress-every must be positive.")
    if args.timing_every <= 0:
        raise SystemExit("--timing-every must be positive.")

    representations_path = (
        Path(args.representations).expanduser().resolve()
        if args.representations
        else Path(args.representations_dir).expanduser().resolve() / "kgram_representations.jsonl"
    )
    if not representations_path.exists():
        raise SystemExit(f"K-gram representations not found: {representations_path}")

    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("DuckDB is required for fuzzy tracing.") from exc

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
            cache_dir=Path(args.cache_dir).expanduser().resolve() if args.cache_dir else default_cache_dir("fuzzy"),
            duckdb_threads=args.duckdb_threads,
            memory_limit=args.memory_limit,
            log_prefix="[fuzzy-trace]",
        )
    print(
        "[fuzzy-trace] start "
        f"index={duckdb_path} representations={representations_path} top_k={args.top_k} "
        f"duckdb_threads={args.duckdb_threads or 'default'} "
        f"memory_limit={args.memory_limit or 'default'} cache_index={args.cache_index}",
        flush=True,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "fuzzy_sentence_traces.jsonl"
    candidate_path = output_dir / "fuzzy_candidate_hits.jsonl"

    query_count = 0
    hit_count = 0
    with trace_path.open("w", encoding="utf-8") as trace_file, candidate_path.open(
        "w",
        encoding="utf-8",
    ) as candidate_file:
        for row in read_jsonl(representations_path):
            query_count += 1
            term_counts = {
                str(term): int(count)
                for term, count in row.get("term_counts", {}).items()
            }
            if not term_counts:
                candidates = []
                context = query_context(row)
                trace_file.write(
                    json.dumps(
                        {
                            **context,
                            "matches": {"fuzzy": candidates},
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
                if query_count % args.progress_every == 0:
                    print(
                        f"[fuzzy-trace] processed {query_count} query sentences hits={hit_count}",
                        flush=True,
                    )
                continue

            term_kgrams = {
                str(item["term"]): [str(gram) for gram in item.get("kgrams", [])]
                for item in row.get("term_kgrams", [])
                if isinstance(item, dict) and item.get("term") is not None
            }
            resolve_started = time.perf_counter()
            fuzzy_matches = resolve_query_terms(
                con,
                term_counts,
                strategy="kgram",
                query_term_kgrams=term_kgrams,
                kgram_size=int(row.get("kgram_size", 3)),
                candidate_selection_mode=args.candidate_selection_mode,
                candidate_selection_cutoff=args.candidate_selection_cutoff,
                candidate_score_mode=args.candidate_score_mode,
                min_query_term_length=args.min_fuzzy_term_length,
                max_edit_distance=args.max_edit_distance,
            )
            resolve_seconds = time.perf_counter() - resolve_started
            resolved_sf = resolved_sentence_frequency(fuzzy_matches)
            resolved_partitions = resolved_partition_count(fuzzy_matches)

            try:
                score_started = time.perf_counter()
                hits = rank_sentences_by_term_similarity(
                    con,
                    row["query_sentence_id"],
                    row["query_text"],
                    term_counts,
                    fuzzy_matches,
                    args.top_k,
                    args.sentence_score_mode,
                )
                score_seconds = time.perf_counter() - score_started
            except Exception:
                print(
                    "[fuzzy-trace] failed "
                    f"query_number={query_count} query_sentence_id={row.get('query_sentence_id')} "
                    f"query_terms={len(term_counts)} fuzzy_matches={len(fuzzy_matches)} "
                    f"resolved_partitions={resolved_partitions} "
                    f"resolved_sentence_frequency={resolved_sf}",
                    file=sys.stderr,
                    flush=True,
                )
                raise
            candidates = [candidate_payload(hit) for hit in hits]
            context = query_context(row)
            hit_count += len(candidates)
            for candidate in candidates:
                candidate_file.write(
                    json.dumps(
                        {
                            **context,
                            "method": "fuzzy",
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
                        "fuzzy_matches": fuzzy_matches,
                        "matches": {"fuzzy": candidates},
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            candidate_file.flush()
            trace_file.flush()
            if query_count % args.timing_every == 0:
                print(
                    "[fuzzy-trace] query "
                    f"seen={query_count} query_sentence_id={row['query_sentence_id']} "
                    f"query_terms={len(term_counts)} fuzzy_matches={len(fuzzy_matches)} "
                    f"resolved_partitions={resolved_partitions} "
                    f"resolved_sentence_frequency={resolved_sf} "
                    f"resolve_seconds={resolve_seconds:.3f} score_seconds={score_seconds:.3f} "
                    f"hits={len(candidates)} total_hits={hit_count}",
                    flush=True,
                )
            if query_count % args.progress_every == 0:
                print(
                    f"[fuzzy-trace] processed {query_count} query sentences hits={hit_count}",
                    flush=True,
                )

    con.close()
    write_json(
        output_dir / "manifest.json",
        {
            "trace_version": TRACE_VERSION,
            "method": "fuzzy",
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
            "top_k": args.top_k,
            "fuzzy": {
                "resolver": "kgram",
                "candidate_score_mode": args.candidate_score_mode,
                "candidate_selection_mode": args.candidate_selection_mode,
                "candidate_selection_cutoff": (
                    args.candidate_selection_cutoff
                    if args.candidate_selection_mode == "fraction"
                    else None
                ),
                "sentence_score_mode": args.sentence_score_mode,
                "min_fuzzy_term_length": args.min_fuzzy_term_length,
                "max_edit_distance": args.max_edit_distance,
            },
            "timing_every": args.timing_every,
            "query_count": query_count,
            "candidate_hit_count": hit_count,
            "outputs": {
                "sentence_traces": str(trace_path),
                "candidate_hits": str(candidate_path),
            },
        },
    )
    print(f"Wrote {query_count} fuzzy sentence traces to {trace_path}", flush=True)


if __name__ == "__main__":
    main()
