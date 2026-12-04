#!/usr/bin/env python3
"""Post-filter a query-entity vocabulary with lightweight word-frequency scores."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_FILE = PROJECT_ROOT / "02_vocabulary" / "outputs" / "query_entities_spacy_filtered.jsonl"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "02_vocabulary" / "outputs" / "query_entities_frequency_filtered.jsonl"
DEFAULT_LANGUAGE = "en"
DEFAULT_WORDLIST = "best"
DEFAULT_ZIPF_THRESHOLD = 5.0
TOKEN_RE = re.compile(r"[\w]+(?:[-'][\w]+)?", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a separate frequency-filtered JSONL artifact from query_entities_spacy_filtered.jsonl."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help=f"Vocabulary JSONL to post-process. Defaults to {DEFAULT_INPUT_FILE}.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"Filtered audit JSONL to write. Defaults to {DEFAULT_OUTPUT_FILE}.",
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="wordfreq language code. Defaults to 'en'.",
    )
    parser.add_argument(
        "--wordlist",
        choices=("best", "small", "large"),
        default=DEFAULT_WORDLIST,
        help="wordfreq wordlist. Defaults to 'best'.",
    )
    parser.add_argument(
        "--zipf-threshold",
        type=float,
        default=DEFAULT_ZIPF_THRESHOLD,
        help="Remove kept single-token terms with Zipf frequency at or above this value. Defaults to 5.0.",
    )
    parser.add_argument(
        "--filter-multi-token",
        action="store_true",
        help="Also remove multi-token terms whose full phrase score is at or above the threshold.",
    )
    return parser.parse_args()


def load_wordfreq_scorer(language: str, wordlist: str) -> Callable[[str], float]:
    try:
        from wordfreq import zipf_frequency
    except ImportError as exc:
        raise SystemExit(
            "This post-filter requires the lightweight 'wordfreq' package. "
            "Install it locally with: python3 -m pip install wordfreq"
        ) from exc

    def score(term: str) -> float:
        return float(zipf_frequency(term, language, wordlist=wordlist))

    return score


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected object record on {path}:{line_number}")
            yield record


def write_jsonl(records: Iterable[dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def annotate_record(
    record: dict[str, Any],
    scorer: Callable[[str], float],
    zipf_threshold: float,
    language: str = DEFAULT_LANGUAGE,
    wordlist: str = DEFAULT_WORDLIST,
    filter_multi_token: bool = False,
) -> dict[str, Any]:
    annotated = dict(record)
    search_normalized = str(annotated.get("search_normalized") or annotated.get("search_entity") or "")
    term_tokens = TOKEN_RE.findall(search_normalized)
    wordfreq_zipf = scorer(search_normalized) if search_normalized else 0.0
    token_zipfs = [{"token": token, "zipf": scorer(token)} for token in term_tokens]
    is_single_token = len(term_tokens) == 1
    kept_by_previous_filters = bool(annotated.get("keep_for_subcorpus", True))
    eligible = kept_by_previous_filters and (is_single_token or filter_multi_token)
    is_common = eligible and wordfreq_zipf >= zipf_threshold

    annotated["post_filter_search_normalized"] = "" if is_common else search_normalized
    annotated["keep_after_frequency_filter"] = kept_by_previous_filters and not is_common
    annotated["frequency_filter_removed"] = bool(is_common)
    annotated["frequency_filter_reason"] = "zipf_at_or_above_threshold" if is_common else ""
    annotated["frequency_filter_source"] = f"wordfreq:{language}:{wordlist}"
    annotated["frequency_filter_zipf_threshold"] = float(zipf_threshold)
    annotated["wordfreq_zipf"] = wordfreq_zipf
    annotated["wordfreq_token_zipfs"] = token_zipfs
    annotated["wordfreq_max_token_zipf"] = max((item["zipf"] for item in token_zipfs), default=0.0)
    annotated["frequency_filter_token_count"] = len(term_tokens)
    return annotated


def annotate_records(
    records: Iterable[dict[str, Any]],
    scorer: Callable[[str], float],
    zipf_threshold: float,
    language: str = DEFAULT_LANGUAGE,
    wordlist: str = DEFAULT_WORDLIST,
    filter_multi_token: bool = False,
) -> Iterable[dict[str, Any]]:
    for record in records:
        yield annotate_record(
            record,
            scorer=scorer,
            zipf_threshold=zipf_threshold,
            language=language,
            wordlist=wordlist,
            filter_multi_token=filter_multi_token,
        )


def main() -> None:
    args = parse_args()
    scorer = load_wordfreq_scorer(args.language, args.wordlist)
    records = list(
        annotate_records(
            read_jsonl(args.input_file),
            scorer=scorer,
            zipf_threshold=args.zipf_threshold,
            language=args.language,
            wordlist=args.wordlist,
            filter_multi_token=args.filter_multi_token,
        )
    )
    written = write_jsonl(records, args.output_file)
    removed = sum(1 for record in records if record["frequency_filter_removed"])
    kept = sum(1 for record in records if record["keep_after_frequency_filter"])
    print(f"Wrote {written} rows to {args.output_file} ({kept} kept, {removed} removed)", file=sys.stderr)


if __name__ == "__main__":
    main()
