#!/usr/bin/env python3
"""Precompute direct lexical query representations for raw generated sentences."""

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

from tracing_common import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    TRACE_VERSION,
    discover_input_paths,
    load_query_sentences,
    query_context,
    query_term_counts,
    write_json,
    write_jsonl,
)
from olmo2ir.stopwords import STOPWORD_SOURCE


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute direct lexical query representations.")
    parser.add_argument("--facts", action="append", dest="inputs", help="Raw fact JSONL file or directory.")
    parser.add_argument("--input", action="append", dest="inputs", help="Raw fact JSONL file or directory.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--input-glob", default="*.jsonl")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "tfidf_representations"),
        help="Directory for direct lexical representation outputs.",
    )
    parser.add_argument("--limit-sentences", type=int)
    args = parser.parse_args()

    started = time.perf_counter()
    if args.limit_sentences is not None and args.limit_sentences <= 0:
        raise SystemExit("--limit-sentences must be positive when set.")

    input_paths = discover_input_paths(args.inputs, args.input_dir, args.input_glob)
    if not input_paths:
        raise SystemExit("No input JSONL files found.")
    query_rows, input_stats = load_query_sentences(input_paths, args.limit_sentences)
    if not query_rows:
        raise SystemExit("No raw sentences found in the selected inputs.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    query_sentence_path = output_dir / "query_sentences.jsonl"
    representations_path = output_dir / "tfidf_representations.jsonl"

    write_jsonl(query_sentence_path, query_rows)
    with representations_path.open("w", encoding="utf-8") as f:
        for row in query_rows:
            term_counts = query_term_counts(row["query_text"], drop_stopwords=True)
            f.write(
                json.dumps(
                    {
                        **query_context(row),
                        "term_counts": dict(sorted(term_counts.items())),
                        "token_count": int(sum(term_counts.values())),
                        "unique_term_count": len(term_counts),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    write_json(
        output_dir / "manifest.json",
        {
            "trace_version": TRACE_VERSION,
            "artifact": "tfidf_representations",
            "representation_scope": "query_only",
            "representation_note": "Query-side term counts only; corpus IDF/BM25 statistics are applied by trace_direct.py.",
            "stopword_filter": {
                "enabled": True,
                "source": STOPWORD_SOURCE,
            },
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "input_files": [str(path) for path in input_paths],
            "input_stats": input_stats,
            "outputs": {
                "query_sentences": str(query_sentence_path),
                "tfidf_representations": str(representations_path),
            },
        },
    )
    print(f"Wrote {len(query_rows)} direct lexical query representations to {representations_path}", flush=True)


if __name__ == "__main__":
    main()
