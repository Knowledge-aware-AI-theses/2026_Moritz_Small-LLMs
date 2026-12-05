#!/usr/bin/env python3
"""Run exact-term sparse TF-IDF tracing without DuckDB scoring."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TRACING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRACING_DIR.parent
for path in (PROJECT_ROOT, TRACING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tracing_common import DEFAULT_OUTPUT_ROOT
from sparse_trace_common import add_sparse_common_args, finalize_sparse_args, run_sparse_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exact sparse TF-IDF sentence tracing.")
    add_sparse_common_args(
        parser,
        default_representations=(
            DEFAULT_OUTPUT_ROOT / "tfidf_representations" / "tfidf_representations.jsonl"
        ),
        default_output=DEFAULT_OUTPUT_ROOT / "sparse_tfidf_traces",
    )
    args = finalize_sparse_args(parser.parse_args(), cache_name="tfidf")
    run_sparse_trace(args, resolver="exact", method="sparse_tfidf")


if __name__ == "__main__":
    main()
