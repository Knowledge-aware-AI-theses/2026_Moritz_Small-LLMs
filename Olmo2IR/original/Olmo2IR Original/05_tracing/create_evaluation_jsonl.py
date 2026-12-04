#!/usr/bin/env python3
"""Export fact-shaped evaluation rows with top candidate sentences attached."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

TRACING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRACING_DIR.parent
for path in (PROJECT_ROOT, TRACING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tracing_common import ( 
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    discover_input_paths,
    load_query_sentences,
    write_json,
)


TRACE_SUFFIXES = ("_sentence_traces.jsonl", "_candidate_hits.jsonl")


def first_present(*values: Any) -> Any:
    """Return the first value that is not None, preserving valid zeros."""

    for value in values:
        if value is not None:
            return value
    return None


def sentence_values(record: dict[str, Any]) -> list[tuple[int, str]]:
    """Return the per-sentence texts that tracing used for one fact record."""

    values = record.get("sentences")
    if isinstance(values, list):
        return [
            (index, value.strip())
            for index, value in enumerate(values)
            if isinstance(value, str) and value.strip()
        ]
    sentence = record.get("sentence")
    if isinstance(sentence, str) and sentence.strip():
        return [(0, sentence.strip())]
    return []


def method_from_trace_path(path: Path) -> str:
    """Derive the trace method label from a method-specific trace filename."""

    name = path.name
    for suffix in TRACE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def trace_sort_key(candidate: dict[str, Any]) -> tuple[float, float]:
    """Sort by explicit rank when present, otherwise by descending score."""

    rank = candidate.get("rank")
    if isinstance(rank, int):
        return float(rank), 0.0
    if isinstance(rank, float):
        return float(rank), 0.0
    score = candidate.get("score")
    if isinstance(score, (int, float)):
        return float("inf"), -float(score)
    return float("inf"), 0.0


def compact_match(candidate: dict[str, Any], sentence_texts: dict[str, str]) -> dict[str, Any]:
    """Keep the evaluation-facing candidate fields small and sentence-centered."""

    sentence_id = candidate.get("candidate_sentence_id") or candidate.get("sentence_id")
    sentence_text = candidate.get("candidate_sentence_text") or candidate.get("sentence_text")
    if not sentence_text and isinstance(sentence_id, str):
        sentence_text = sentence_texts.get(sentence_id)

    matched_terms = candidate.get("candidate_matched_terms") or candidate.get("matched_terms")
    if isinstance(matched_terms, str):
        matched_terms = [term for term in matched_terms.split(",") if term]

    result = {
        "rank": candidate.get("rank"),
        "score": candidate.get("score"),
        "sentence": sentence_text,
        "sentence_id": sentence_id,
        "doc_id": first_present(candidate.get("candidate_doc_id"), candidate.get("doc_id")),
        "sentence_index": first_present(
            candidate.get("candidate_sentence_index"),
            candidate.get("sentence_index"),
        ),
        "subset": first_present(candidate.get("candidate_subset"), candidate.get("subset")),
        "source_doc_id": first_present(
            candidate.get("candidate_source_doc_id"),
            candidate.get("source_doc_id"),
        ),
        "retention_path": first_present(
            candidate.get("candidate_retention_path"),
            candidate.get("retention_path"),
        ),
        "matched_terms": matched_terms,
    }

    for source_key, output_key in (
        ("candidate_shard_id", "shard_id"),
        ("candidate_row_index", "row_index"),
        ("candidate_vector_index", "vector_index"),
        ("candidate_char_start", "char_start"),
        ("candidate_char_end", "char_end"),
    ):
        value = candidate.get(source_key)
        if value is not None:
            result[output_key] = value
    return result


def discover_trace_paths(
    explicit_traces: list[str] | None,
    trace_dirs: list[str] | None,
    trace_glob: str,
) -> list[Path]:
    paths: list[Path] = []
    for raw in explicit_traces or []:
        path = Path(raw).expanduser()
        if path.is_dir():
            paths.extend(sorted(child.resolve() for child in path.rglob(trace_glob) if child.is_file()))
        elif path.is_file():
            paths.append(path.resolve())
        else:
            raise SystemExit(f"Trace path does not exist: {path}")
    for raw_dir in trace_dirs or []:
        root = Path(raw_dir).expanduser()
        if not root.is_dir():
            raise SystemExit(f"Trace directory does not exist: {root}")
        paths.extend(sorted(child.resolve() for child in root.rglob(trace_glob) if child.is_file()))
    if not paths:
        paths.extend(sorted(DEFAULT_OUTPUT_ROOT.rglob(trace_glob)))

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            deduped.append(path)
    return deduped


def load_trace_matches(
    trace_paths: Iterable[Path],
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], list[str], set[str]]:
    """Load method-keyed candidate lists by query sentence id."""

    matches: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    methods: list[str] = []
    seen_methods: set[str] = set()
    missing_text_sentence_ids: set[str] = set()

    for path in trace_paths:
        file_method = method_from_trace_path(path)
        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                query_id = row.get("query_sentence_id")
                if not isinstance(query_id, str) or not query_id:
                    raise SystemExit(f"Missing query_sentence_id in {path}:{line_number}")

                if isinstance(row.get("matches"), dict):
                    row_matches = row["matches"]
                    for raw_method, raw_candidates in row_matches.items():
                        method = str(raw_method) if raw_method else file_method
                        if not isinstance(raw_candidates, list):
                            continue
                        if method not in seen_methods:
                            seen_methods.add(method)
                            methods.append(method)
                        for candidate in raw_candidates:
                            if isinstance(candidate, dict):
                                matches[query_id][method].append(candidate)
                                sentence_id = candidate.get("candidate_sentence_id")
                                if (
                                    isinstance(sentence_id, str)
                                    and not candidate.get("candidate_sentence_text")
                                ):
                                    missing_text_sentence_ids.add(sentence_id)
                else:
                    method = str(row.get("method") or file_method)
                    if method not in seen_methods:
                        seen_methods.add(method)
                        methods.append(method)
                    matches[query_id][method].append(row)
                    sentence_id = row.get("candidate_sentence_id")
                    if isinstance(sentence_id, str) and not row.get("candidate_sentence_text"):
                        missing_text_sentence_ids.add(sentence_id)

    for method_matches in matches.values():
        for method, candidates in list(method_matches.items()):
            method_matches[method] = sorted(candidates, key=trace_sort_key)
    return matches, methods, missing_text_sentence_ids


def load_sentence_texts(index: str | None, sentence_ids: set[str]) -> dict[str, str]:
    """Hydrate missing candidate sentence text from the index catalog when available."""

    if not index or not sentence_ids:
        return {}
    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("--index requires duckdb to hydrate candidate sentence text.") from exc

    raw_index = Path(index).expanduser().resolve()
    duckdb_path = raw_index / "index.duckdb" if raw_index.is_dir() else raw_index
    if not duckdb_path.exists():
        raise SystemExit(f"Index DuckDB file not found: {duckdb_path}")

    lookup: dict[str, str] = {}
    ids = sorted(sentence_ids)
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


def query_lookup_key(row: dict[str, Any]) -> tuple[str, int, int, str]:
    return (
        str(row["source_file_absolute"]),
        int(row["source_record_index"]),
        int(row["source_sentence_index"]),
        str(row["query_text"]),
    )


def iter_evaluation_rows(
    input_paths: list[Path],
    query_rows: list[dict[str, Any]],
    matches: dict[str, dict[str, list[dict[str, Any]]]],
    methods: list[str],
    sentence_texts: dict[str, str],
    *,
    top_k: int,
) -> Iterable[dict[str, Any]]:
    query_by_source = {query_lookup_key(row): row for row in query_rows}
    for path in input_paths:
        resolved_path = path.resolve()
        source_file_absolute = str(resolved_path)
        with path.open("r", encoding="utf-8") as f:
            for record_index, line in enumerate(f):
                if not line.strip():
                    continue
                record = json.loads(line)
                for source_sentence_index, text in sentence_values(record):
                    query_row = query_by_source.get(
                        (source_file_absolute, record_index, source_sentence_index, text)
                    )
                    if query_row is None:
                        raise SystemExit(
                            "Could not recover query_sentence_id for "
                            f"{path}:{record_index + 1} sentence_index={source_sentence_index}"
                        )
                    query_id = str(query_row["query_sentence_id"])
                    output_row = dict(record)
                    output_row["sentence"] = text
                    output_row["query_sentence_id"] = query_id
                    output_row["source_file"] = query_row["source_file"]
                    output_row["source_file_absolute"] = query_row["source_file_absolute"]
                    output_row["source_record_line"] = query_row["source_record_line"]
                    output_row["source_record_index"] = query_row["source_record_index"]
                    output_row["source_sentence_index"] = source_sentence_index
                    output_row["top_matches_by_method"] = {
                        method: [
                            compact_match(candidate, sentence_texts)
                            for candidate in matches.get(query_id, {}).get(method, [])[:top_k]
                        ]
                        for method in methods
                    }
                    yield output_row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a fact-shaped JSONL evaluation file with top sentence matches."
    )
    parser.add_argument("--input", action="append", dest="inputs", help="Fact JSONL file or directory.")
    parser.add_argument("--facts", action="append", dest="inputs", help="Alias for --input.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--input-glob", default="*.jsonl")
    parser.add_argument(
        "--trace",
        action="append",
        dest="traces",
        help="Trace JSONL file or directory. Repeatable.",
    )
    parser.add_argument(
        "--trace-dir",
        action="append",
        dest="trace_dirs",
        help="Directory containing method-specific trace JSONL files. Repeatable.",
    )
    parser.add_argument("--trace-glob", default="*_sentence_traces.jsonl")
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_ROOT / "evaluation" / "top3_sentence_matches.jsonl"),
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--index",
        help="Optional index.duckdb path or index directory used to hydrate missing candidate sentence text.",
    )
    args = parser.parse_args()

    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")

    started = time.perf_counter()
    input_paths = discover_input_paths(args.inputs, args.input_dir, args.input_glob)
    if not input_paths:
        raise SystemExit("No input JSONL files found.")
    trace_paths = discover_trace_paths(args.traces, args.trace_dirs, args.trace_glob)
    if not trace_paths:
        raise SystemExit("No trace JSONL files found.")

    query_rows, input_stats = load_query_sentences(input_paths)
    matches, methods, missing_text_sentence_ids = load_trace_matches(trace_paths)
    sentence_texts = load_sentence_texts(args.index, missing_text_sentence_ids)

    output_file = Path(args.output_file).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with output_file.open("w", encoding="utf-8") as f:
        for row in iter_evaluation_rows(
            input_paths,
            query_rows,
            matches,
            methods,
            sentence_texts,
            top_k=args.top_k,
        ):
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            row_count += 1

    write_json(
        output_file.with_suffix(output_file.suffix + ".manifest.json"),
        {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "input_files": [str(path) for path in input_paths],
            "input_stats": input_stats,
            "trace_files": [str(path) for path in trace_paths],
            "methods": methods,
            "top_k": args.top_k,
            "index": str(Path(args.index).expanduser().resolve()) if args.index else None,
            "hydrated_candidate_sentence_texts": len(sentence_texts),
            "output_file": str(output_file),
            "output_rows": row_count,
        },
    )
    print(
        f"Wrote {row_count} evaluation rows with top {args.top_k} matches to {output_file}",
        flush=True,
    )


if __name__ == "__main__":
    main()
