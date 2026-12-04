#!/usr/bin/env python3
"""Export literal top-k sentence matches per query, one JSONL file per method.

The candidate-hit trace files already carry every query field we need
(query_text, source_file, source_record_index, source_sentence_index, ...)
on each row, so this script reads only those trace files -- no join back
against the original fact input files is needed.

One output row = one query sentence, with its literal text/provenance and
its top-k candidate matches (literal sentence text + score), for a single
method. One output file per method.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
import sys


# Fields copied once per query (taken from the first row seen for that query).
QUERY_FIELDS = (
    "query_sentence_id",
    "query_text",
    "query_entity",
    "parent_entity",
    "source_dataset",
    "source_file",
    "source_file_absolute",
    "source_record_index",
    "source_record_line",
    "source_sentence_index",
)

def discover_trace_files(trace_dirs: list[str], trace_files: list[str], trace_glob: str) -> list[Path]:
    paths: list[Path] = []
    for raw in trace_files or []:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            print(f"[WARNING] Trace file not found, skipping: {path}", file=sys.stderr, flush=True)
            continue
        paths.append(path)
    for raw in trace_dirs or []:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            print(f"[WARNING] Trace directory not found, skipping: {root}", file=sys.stderr, flush=True)
            continue
        paths.extend(sorted(root.rglob(trace_glob)))
    if not paths:
        print("[WARNING] No valid trace files found.", file=sys.stderr, flush=True)
        return []
    
    seen: set[Path] = set()
    result = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            result.append(p)
    return result


def sort_key(candidate: dict[str, Any]) -> tuple[float, float]:
    """Lower rank first; if no rank, fall back to higher score first."""
    rank = candidate.get("rank")
    if isinstance(rank, (int, float)):
        return (float(rank), 0.0)
    score = candidate.get("score")
    if isinstance(score, (int, float)):
        return (float("inf"), -float(score))
    return (float("inf"), 0.0)


class TopKHeap:
    """Keeps only the k best rows (by sort_key, ascending = better) in memory.

    A single query can have dozens of candidate rows (rank 90+ was seen in
    practice). Keeping every row until the end and truncating at write time
    means memory grows with the total number of candidate rows across every
    trace file, not with the number of rows actually kept. This keeps a
    bounded max-heap of size k instead, so memory stays flat regardless of
    how many candidates a query ends up with.
    """

    __slots__ = ("k", "_heap", "_counter")

    def __init__(self, k: int) -> None:
        self.k = k
        self._heap: list[tuple[tuple[float, float], int, dict[str, Any]]] = []
        self._counter = itertools.count()

    def add(self, row: dict[str, Any]) -> None:
        key = sort_key(row)
        neg_key = (-key[0], -key[1])
        entry = (neg_key, next(self._counter), row)
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, entry)
        elif neg_key > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)

    def best_rows(self) -> list[dict[str, Any]]:
        return [row for _, _, row in sorted(self._heap, key=lambda e: e[0], reverse=True)]


def compact_candidate(row: dict[str, Any]) -> dict[str, Any]:
    matched_terms = row.get("matched_terms")
    if isinstance(matched_terms, str):
        matched_terms = [t for t in matched_terms.split(",") if t]

    return {
        "rank": row.get("rank"),
        "score": row.get("score"),
        "sentence": row.get("candidate_sentence_text"),
        "sentence_id": row.get("candidate_sentence_id"),
        "matched_terms": matched_terms,
        "doc_id": row.get("candidate_doc_id"),
        "source_doc_id": row.get("candidate_source_doc_id"),
        "subset": row.get("candidate_subset"),
    }


def load_sentence_texts(index: str | None, sentence_ids: set[str]) -> dict[str, str]:
    """Hydrate candidate sentence text from the index catalog when it's missing in the trace."""
    if not index or not sentence_ids:
        return {}
    try:
        import duckdb
    except ImportError as exc:
        raise SystemExit("--index requires duckdb to hydrate candidate sentence text.") from exc

    raw_index = Path(index).expanduser().resolve()
    duckdb_path = raw_index / "index.duckdb" if raw_index.is_dir() else raw_index
    if not duckdb_path.exists():
        raise SystemExit(f"Index DuckDB file not found: {duckdb_path}")

    ids = sorted(sentence_ids)
    lookup: dict[str, str] = {}
    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        for start in range(0, len(ids), 1000):
            chunk = ids[start : start + 1000]
            values_sql = ", ".join("(?)" for _ in chunk)
            rows = con.execute(
                f"""
                WITH wanted(sentence_id) AS (VALUES {values_sql})
                SELECT s.sentence_id, s.sentence_text
                FROM sentences s
                JOIN wanted USING (sentence_id)
                """,
                chunk,
            ).fetchall()
            for sentence_id, sentence_text in rows:
                if sentence_text is not None:
                    lookup[str(sentence_id)] = str(sentence_text)
    finally:
        con.close()
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="append", dest="trace_files", help="Trace/candidate-hit JSONL file. Repeatable.")
    parser.add_argument("--trace-dir", action="append", dest="trace_dirs", help="Directory of trace files. Repeatable.")
    parser.add_argument("--trace-glob", default="*_candidate_hits.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory to write one JSONL file per method into.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--index", help="Optional index.duckdb path/dir, used only to hydrate sentence text if a trace row has none.")
    args = parser.parse_args()

    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")

    trace_paths = discover_trace_files(args.trace_dirs, args.trace_files, args.trace_glob)

    # data[method][query_sentence_id] = {"query": {...}, "topk": TopKHeap(top_k)}
    data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for path in trace_paths:
        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                method = row.get("method")
                if not method:
                    raise SystemExit(f"Row missing 'method' field: {path}:{line_number}")
                query_id = row.get("query_sentence_id")
                if not query_id:
                    raise SystemExit(f"Row missing 'query_sentence_id' field: {path}:{line_number}")

                bucket = data[method].setdefault(
                    query_id,
                    {"query": {field: row.get(field) for field in QUERY_FIELDS}, "topk": TopKHeap(args.top_k)},
                )
                bucket["topk"].add(row)

    # Only hydrate sentence text for the (bounded) rows we actually kept.
    missing_text_ids: set[str] = set()
    for queries in data.values():
        for bucket in queries.values():
            for row in bucket["topk"].best_rows():
                sentence_id = row.get("candidate_sentence_id")
                if sentence_id and not row.get("candidate_sentence_text"):
                    missing_text_ids.add(sentence_id)

    sentence_texts = load_sentence_texts(args.index, missing_text_ids)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for method, queries in data.items():
        out_path = output_dir / f"{method}_top{args.top_k}_matches.jsonl"
        ordered_queries = sorted(
            queries.values(),
            key=lambda q: (
                q["query"].get("source_file") or "",
                q["query"].get("source_record_index") if q["query"].get("source_record_index") is not None else -1,
                q["query"].get("source_sentence_index") if q["query"].get("source_sentence_index") is not None else -1,
            ),
        )
        with out_path.open("w", encoding="utf-8") as f:
            for entry in ordered_queries:
                candidates = entry["topk"].best_rows()
                top_matches = []
                for c in candidates:
                    compact = compact_candidate(c)
                    if not compact["sentence"]:
                        compact["sentence"] = sentence_texts.get(compact["sentence_id"])
                    top_matches.append(compact)
                output_row = dict(entry["query"])
                output_row["top_matches"] = top_matches
                f.write(json.dumps(output_row, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"[{method}] wrote {len(ordered_queries)} query rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()