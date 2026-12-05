"""Small shared helpers for the staged OLMo2IR corpus-reduction scripts."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATASET_ID = "allenai/olmo-mix-1124"
JSON_GZ_GLOBS = ("data/*/*.json.gz", "data/*/**/*.json.gz")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
TOKEN_RE = re.compile(r"[\w]+(?:[-'][\w]+)?", re.UNICODE)


def jsonl_paths(inputs: list[str] | None, input_dir: str | None, input_glob: str) -> list[Path]:
    paths = [Path(path).expanduser().resolve() for path in (inputs or [])]
    if input_dir:
        paths.extend(sorted(Path(input_dir).expanduser().glob(input_glob)))
    seen: set[Path] = set()
    deduped: list[Path] = []
    for path in paths:
        if path.is_file() and path not in seen:
            seen.add(path)
            deduped.append(path)
    return deduped


def read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if line.strip():
                yield index, json.loads(line)


def read_json_gz(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if line.strip():
                yield index, json.loads(line)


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
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    tmp.replace(path)


def load_vocabulary_terms(path: Path) -> list[str]:
    """Load retained search terms from either the base or frequency-filtered vocabulary schema."""

    terms: set[str] = set()
    for _, record in read_jsonl(path):
        if "post_filter_search_normalized" in record or "keep_after_frequency_filter" in record:
            if not record.get("keep_after_frequency_filter", False):
                continue
            term = record.get("post_filter_search_normalized", "")
        else:
            if record.get("keep_for_subcorpus") is False:
                continue
            term = record.get("search_normalized", "")
        if term:
            terms.add(term)
    return sorted(terms)


def load_target_topics(path: Path, max_topics: int | None = None) -> tuple[list[str], int]:
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    topic_rows = payload.get("topics", [])
    if not isinstance(topic_rows, list):
        raise SystemExit("Topic collection has invalid topics field.")
    if max_topics is not None and max_topics <= 0:
        raise SystemExit("--max-target-topics must be positive when set.")

    selected_rows = topic_rows[:max_topics] if max_topics is not None else topic_rows
    topics: list[str] = []
    seen: set[str] = set()
    for row in selected_rows:
        if isinstance(row, dict) and row.get("topic") not in (None, ""):
            topic = str(row["topic"])
            if topic not in seen:
                seen.add(topic)
                topics.append(topic)
    return topics, len(topic_rows)


def resolve_topic_collection_path(path: Path, top_k: int) -> Path:
    expanded = path.expanduser()
    if expanded.is_dir():
        candidate = expanded / f"topic_collection_k{top_k}.json"
        if not candidate.exists():
            raise SystemExit(f"Topic collection not found for --top-k {top_k}: {candidate}")
        return candidate
    return expanded


def fact_texts(record: dict[str, Any], include_tuples: bool = False) -> list[tuple[str, str]]:
    texts: list[tuple[str, str]] = []
    sentence = record.get("sentence")
    if isinstance(sentence, str) and sentence.strip():
        texts.append(("sentence", sentence.strip()))
    for key in ("sentences", "facts", "bullets"):
        values = record.get(key)
        if isinstance(values, list):
            for value in values:
                if isinstance(value, str) and value.strip():
                    texts.append((key, value.strip()))
    if include_tuples:
        for key in ("triples", "quadruples", "tuples"):
            values = record.get(key)
            if isinstance(values, list):
                for value in values:
                    if isinstance(value, dict):
                        parts = [
                            str(value[field]).strip()
                            for field in ("subject", "predicate", "object", "context", "time", "location")
                            if value.get(field) not in (None, "")
                        ]
                        if parts:
                            texts.append((key, " ".join(parts)))
                    elif isinstance(value, (list, tuple)):
                        parts = [str(item).strip() for item in value if item not in (None, "")]
                        if parts:
                            texts.append((key, " ".join(parts)))
    return texts


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    start = 0
    for match in SENTENCE_BOUNDARY_RE.finditer(text):
        end = match.start()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end, text[start:end]))
        start = match.end()
    end = len(text)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        spans.append((start, end, text[start:end]))
    return spans


def first_sentence(text: str) -> str:
    spans = split_sentences(text)
    return spans[0][2] if spans else text.strip()


def discover_shards(input_root: Path, subsets: list[str] | None = None) -> list[Path]:
    allowed = set(subsets or [])
    seen: set[Path] = set()
    shards: list[Path] = []
    for pattern in JSON_GZ_GLOBS:
        for shard in input_root.glob(pattern):
            if not shard.is_file() or shard in seen:
                continue
            subset = infer_subset(input_root, shard)
            if allowed and subset not in allowed:
                continue
            seen.add(shard)
            shards.append(shard)
    return sorted(shards)


def infer_subset(input_root: Path, shard: Path) -> str:
    parts = shard.relative_to(input_root).parts
    if "data" in parts:
        index = parts.index("data")
        if index + 1 < len(parts):
            return parts[index + 1]
    return parts[-2] if len(parts) >= 2 else "default"


def stable_doc_id(subset: str, split: str, shard_relpath: str, row_index: int, text: str) -> str:
    text_hash = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
    payload = f"{DATASET_ID}\0{subset}\0{split}\0{shard_relpath}\0{row_index}\0{text_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_sentence_id(doc_id: str, sentence_index: int, start: int, end: int, text: str) -> str:
    payload = f"{doc_id}\0{sentence_index}\0{start}\0{end}\0{text}"
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def hash_embedding(text: str, dim: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float32)
    for token in TOKEN_RE.findall(text.casefold()):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector
