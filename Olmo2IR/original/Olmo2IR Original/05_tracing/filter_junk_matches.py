#!/usr/bin/env python3
"""Filter SQL-dump-like junk sentences out of top-k match files.

Runs *after* create_topk_matches.py. Some retrieved "sentences" turn out to
be sentence-splitter artifacts on DB dumps / log dumps (e.g. long chains of
`INSERT INTO ... VALUES (...)`), which aren't useful matches. This writes a
new top-k file per method with those candidates simply missing from
top_matches, plus a short JSON summary of *why* things were removed
(counts per reason, per file and in total) -- no removed example text, since
that's easy to recover by diffing against the original top-k file.

Junk heuristics (any one is enough to flag a candidate):
  - SQL-dump keyword density (INSERT INTO / VALUES ( / SELECT ... FROM / ...)
  - more than --max-newlines literal newlines embedded in the text
  - alphabetic-character ratio below --min-alpha-ratio (lots of digits/punct)
  - length above --max-length characters
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


SQL_DUMP_PATTERN = re.compile(
    r"\bINSERT INTO\b"
    r"|\bVALUES\s*\("
    r"|\bSELECT\b.{0,80}?\bFROM\b"
    r"|\bUPDATE\b.{0,80}?\bSET\b"
    r"|\bCREATE TABLE\b"
    r"|\bDROP TABLE\b"
    r"|\bALTER TABLE\b",
    re.IGNORECASE,
)


def junk_reasons(
    text: str,
    *,
    max_length: int,
    max_newlines: int,
    min_alpha_ratio: float,
    sql_hits_min: int,
) -> list[str]:
    if not text:
        return []
    reasons = []

    if len(text) > max_length:
        reasons.append("length")

    if text.count("\n") > max_newlines:
        reasons.append("newlines")

    alpha_ratio = sum(c.isalpha() for c in text) / len(text)
    if alpha_ratio < min_alpha_ratio:
        reasons.append("alpha_ratio")

    if len(SQL_DUMP_PATTERN.findall(text)) >= sql_hits_min:
        reasons.append("sql_hits")

    return reasons


def discover_input_files(inputs: list[str], input_dir: str | None, input_glob: str) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs or []:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Input file not found: {path}")
        paths.append(path)
    if input_dir:
        root = Path(input_dir).expanduser().resolve()
        if not root.is_dir():
            raise SystemExit(f"Input directory not found: {root}")
        paths.extend(sorted(root.glob(input_glob)))
    if not paths:
        raise SystemExit("No input files given (use --input and/or --input-dir).")
    seen: set[Path] = set()
    result = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            result.append(p)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", dest="inputs", help="A top-k match JSONL file. Repeatable.")
    parser.add_argument("--input-dir", help="Directory containing top-k match JSONL files.")
    parser.add_argument("--input-glob", default="*_top*_matches.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=500, help="Max sentence length in characters.")
    parser.add_argument("--max-newlines", type=int, default=1, help="Max literal newlines allowed in a sentence.")
    parser.add_argument("--min-alpha-ratio", type=float, default=0.6, help="Min fraction of alphabetic characters.")
    parser.add_argument("--sql-hits-min", type=int, default=2, help="SQL-keyword hits at/above this flag as junk.")
    parser.add_argument(
        "--report-file",
        help="Path to write a JSON summary report (reason counts only, no example text).",
    )
    args = parser.parse_args()

    input_paths = discover_input_files(args.inputs, args.input_dir, args.input_glob)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_file_stats: dict[str, dict[str, Any]] = {}
    total_reason_counts: dict[str, int] = {}
    total_matches = 0
    total_removed = 0
    total_queries = 0
    total_queries_emptied = 0

    for path in input_paths:
        out_path = output_dir / path.name
        kept_matches = 0
        removed_matches = 0
        query_count = 0
        emptied = 0
        reason_counts: dict[str, int] = {}

        with path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                query_count += 1
                matches = row.get("top_matches", [])
                filtered = []
                for match in matches:
                    reasons = junk_reasons(
                        match.get("sentence") or "",
                        max_length=args.max_length,
                        max_newlines=args.max_newlines,
                        min_alpha_ratio=args.min_alpha_ratio,
                        sql_hits_min=args.sql_hits_min,
                    )
                    if reasons:
                        removed_matches += 1
                        for reason in reasons:
                            reason_counts[reason] = reason_counts.get(reason, 0) + 1
                            total_reason_counts[reason] = total_reason_counts.get(reason, 0) + 1
                    else:
                        filtered.append(match)
                        kept_matches += 1

                if matches and not filtered:
                    emptied += 1

                row["top_matches"] = filtered
                fout.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

        print(
            f"[{path.name}] queries={query_count} kept_matches={kept_matches} "
            f"removed_matches={removed_matches} queries_emptied={emptied} -> {out_path}",
            flush=True,
        )
        per_file_stats[path.name] = {
            "queries": query_count,
            "kept_matches": kept_matches,
            "removed_matches": removed_matches,
            "queries_emptied": emptied,
            "reason_counts": reason_counts,
        }
        total_matches += kept_matches + removed_matches
        total_removed += removed_matches
        total_queries += query_count
        total_queries_emptied += emptied

    print(
        f"TOTAL: {total_removed}/{total_matches} matches removed as junk across {total_queries} queries "
        f"({total_queries_emptied} queries left with zero matches).",
        flush=True,
    )

    if args.report_file:
        report_file = Path(args.report_file).expanduser().resolve()
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(
            json.dumps(
                {
                    "thresholds": {
                        "max_length": args.max_length,
                        "max_newlines": args.max_newlines,
                        "min_alpha_ratio": args.min_alpha_ratio,
                        "sql_hits_min": args.sql_hits_min,
                    },
                    "total": {
                        "queries": total_queries,
                        "kept_matches": total_matches - total_removed,
                        "removed_matches": total_removed,
                        "queries_emptied": total_queries_emptied,
                        "reason_counts": total_reason_counts,
                    },
                    "per_file": per_file_stats,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print(f"Summary report: {report_file}", flush=True)


if __name__ == "__main__":
    main()
