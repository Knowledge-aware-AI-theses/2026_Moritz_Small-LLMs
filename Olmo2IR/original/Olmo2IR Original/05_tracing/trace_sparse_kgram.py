#!/usr/bin/env python3
"""Run k-gram-resolved sparse TF-IDF tracing without DuckDB scoring."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TRACING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRACING_DIR.parent
for path in (PROJECT_ROOT, TRACING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tracing_common import DEFAULT_KGRAM_SIZE, DEFAULT_OUTPUT_ROOT
from sparse_trace_common import add_sparse_common_args, finalize_sparse_args, run_sparse_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Run k-gram sparse TF-IDF sentence tracing.")
    add_sparse_common_args(
        parser,
        default_representations=(
            DEFAULT_OUTPUT_ROOT / "kgram_representations" / "kgram_representations.jsonl"
        ),
        default_output=DEFAULT_OUTPUT_ROOT / "sparse_kgram_traces",
    )
    parser.add_argument("--kgram-size", type=int, default=DEFAULT_KGRAM_SIZE)
    parser.add_argument(
        "--candidate-selection-mode",
        choices=("best", "fraction"),
        default="best",
    )
    parser.add_argument(
        "--candidate-selection-cutoff",
        type=float,
        default=1.0,
        help="Fraction of sorted k-gram candidates to keep when --candidate-selection-mode fraction.",
    )
    parser.add_argument(
        "--min-kgram-term-length",
        type=int,
        default=1,
        help="Minimum normalized query-token length eligible for k-gram term expansion.",
    )
    args = finalize_sparse_args(parser.parse_args(), cache_name="tfidf")
    if args.kgram_size <= 0:
        raise SystemExit("--kgram-size must be positive.")
    if args.min_kgram_term_length <= 0:
        raise SystemExit("--min-kgram-term-length must be positive.")
    run_sparse_trace(args, resolver="kgram", method="sparse_kgram")


if __name__ == "__main__":
    main()
