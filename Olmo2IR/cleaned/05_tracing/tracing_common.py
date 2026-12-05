"""Shared helpers for sentence tracing entry points."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from olmo2ir.normalization import normalize_text
from olmo2ir.stopwords import STOPWORDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "02_vocabulary" / "topicClassificationInputData"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "05_tracing" / "outputs"
TRACE_VERSION = "sentence-tracing-v1"
DEFAULT_KGRAM_SIZE = 3
TOKEN_RE = re.compile(r"[\w]+(?:[-'][\w]+)?", re.UNICODE)
CANDIDATE_FIELD_RENAMES = {
    "sentence_id": "candidate_sentence_id",
    "doc_id": "candidate_doc_id",
    "sentence_text": "candidate_sentence_text",
    "sentence_index": "candidate_sentence_index",
    "char_start": "candidate_char_start",
    "char_end": "candidate_char_end",
    "subset": "candidate_subset",
    "shard_id": "candidate_shard_id",
    "row_index": "candidate_row_index",
    "source_doc_id": "candidate_source_doc_id",
    "retention_path": "candidate_retention_path",
    "vector_index": "candidate_vector_index",
}


def query_term_counts(text: str, drop_stopwords: bool = False) -> Counter[str]:
    """Normalize query text and return unigram term-frequency counts."""

    terms = TOKEN_RE.findall(normalize_text(text))
    if drop_stopwords:
        terms = [term for term in terms if term not in STOPWORDS]
    return Counter(terms)


def discover_input_paths(
    explicit_inputs: list[str] | None,
    input_dir: str | None,
    input_glob: str,
) -> list[Path]:
    paths: list[Path] = []
    for raw_input in explicit_inputs or []:
        path = Path(raw_input).expanduser()
        if path.is_dir():
            paths.extend(sorted(child.resolve() for child in path.glob(input_glob) if child.is_file()))
        elif path.is_file():
            paths.append(path.resolve())
        else:
            raise SystemExit(f"Input path does not exist: {path}")
    if not paths and input_dir:
        root = Path(input_dir).expanduser()
        paths.extend(sorted(child.resolve() for child in root.glob(input_glob) if child.is_file()))

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            deduped.append(path)
    return deduped


def load_query_sentences(
    input_paths: list[Path],
    limit_sentences: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    query_rows: list[dict[str, Any]] = []
    input_stats = {
        "input_files": len(input_paths),
        "records": 0,
        "records_without_sentences": 0,
        "query_sentences": 0,
    }
    for path in input_paths:
        resolved_path = path.resolve()
        try:
            source_file = str(resolved_path.relative_to(PROJECT_ROOT))
        except ValueError:
            source_file = str(resolved_path)

        with path.open("r", encoding="utf-8") as f:
            for record_index, line in enumerate(f):
                if not line.strip():
                    continue
                record = json.loads(line)
                input_stats["records"] += 1

                sentence_values: list[tuple[int, str]] = []
                values = record.get("sentences")
                if isinstance(values, list):
                    sentence_values = [
                        (index, value.strip())
                        for index, value in enumerate(values)
                        if isinstance(value, str) and value.strip()
                    ]
                else:
                    sentence = record.get("sentence")
                    if isinstance(sentence, str) and sentence.strip():
                        sentence_values = [(0, sentence.strip())]

                if not sentence_values:
                    input_stats["records_without_sentences"] += 1
                    continue

                for source_sentence_index, text in sentence_values:
                    source_record_line = record_index + 1
                    id_payload = f"{source_file}\0{source_record_line}\0{source_sentence_index}\0{text}"
                    query_rows.append(
                        {
                            "query_sentence_id": (
                                "qs_"
                                + hashlib.sha256(
                                    id_payload.encode("utf-8", errors="replace")
                                ).hexdigest()[:24]
                            ),
                            "query_text": text,
                            "sentence_sha256": hashlib.sha256(
                                text.encode("utf-8", errors="replace")
                            ).hexdigest(),
                            "source_file": source_file,
                            "source_dataset": resolved_path.stem,
                            "source_file_absolute": str(resolved_path),
                            "source_record_line": source_record_line,
                            "source_record_index": record_index,
                            "source_sentence_index": source_sentence_index,
                            "query_entity": record.get("query_entity"),
                            "parent_entity": record.get("parent_entity"),
                            "depth": record.get("depth"),
                            "record_id": record.get("id") or record.get("query_id"),
                        }
                    )
                    input_stats["query_sentences"] += 1
                    if (
                        limit_sentences is not None
                        and input_stats["query_sentences"] >= limit_sentences
                    ):
                        break
                if (
                    limit_sentences is not None
                    and input_stats["query_sentences"] >= limit_sentences
                ):
                    break
        if limit_sentences is not None and input_stats["query_sentences"] >= limit_sentences:
            break
    return query_rows, input_stats


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def source_dataset_from_row(row: dict[str, Any]) -> str | None:
    value = row.get("source_dataset")
    if isinstance(value, str) and value.strip():
        return value
    source_file = row.get("source_file") or row.get("source_file_absolute")
    if isinstance(source_file, str) and source_file.strip():
        return Path(source_file).stem
    return None


def query_context(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "query_sentence_id": row["query_sentence_id"],
        "query_text": row["query_text"],
        "query_entity": row.get("query_entity"),
        "parent_entity": row.get("parent_entity"),
        "depth": row.get("depth"),
        "source_dataset": source_dataset_from_row(row),
        "source_file": row["source_file"],
        "source_file_absolute": row.get("source_file_absolute"),
        "source_record_line": row["source_record_line"],
        "source_record_index": row["source_record_index"],
        "source_sentence_index": row["source_sentence_index"],
        "sentence_sha256": row["sentence_sha256"],
        "record_id": row.get("record_id"),
    }


def candidate_payload(hit: dict[str, Any]) -> dict[str, Any]:
    ignored = {"query_id", "query_text", "query_terms", "resolved_query_terms"}
    payload: dict[str, Any] = {}
    for key, value in hit.items():
        if key in ignored:
            continue
        payload[CANDIDATE_FIELD_RENAMES.get(key, key)] = value
    return payload


def manifest_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path
