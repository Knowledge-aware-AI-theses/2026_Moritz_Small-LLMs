#!/usr/bin/env python
"""Run topic prefiltering and query-entity matching in one corpus pass."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ahocorasick

from olmo2ir.normalization import normalize_text
from olmo2ir.pipeline_utils import (
    DATASET_ID,
    TOKEN_RE,
    discover_shards,
    infer_subset,
    load_vocabulary_terms,
    load_target_topics,
    resolve_topic_collection_path,
    split_sentences,
    stable_doc_id,
    stable_sentence_id,
    write_json,
    write_jsonl,
    write_parquet,
)
from olmo2ir.topic_classifier import build_topic_classifier

SOURCE_MAPPING_PATH = PROJECT_ROOT / "01_dataset" / "source_mapping.csv"
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"
DEFAULT_DOCS_PER_TASK = 512
DEFAULT_PENDING_TASKS_PER_WORKER = 4
DEFAULT_PROGRESS_INTERVAL_SECONDS = 60.0
SHARD_OUTPUT_DIRS = (
    "documents",
    "unmatched_documents",
    "topic_rejected_documents",
    "sentences",
    "sentence_postings",
)

WORKER_CONFIG: dict[str, Any] | None = None
WORKER_SOURCE_MAPPING: dict[str, dict[str, Any]] = {}
WORKER_TARGET_TOPICS: set[str] = set()
WORKER_CLASSIFIER: Any = None
WORKER_MATCHER: "BoundaryMatcher | None" = None


@dataclass(frozen=True)
class InputUnit:
    path: Path
    unit_relpath: str
    source_shard_relpath: str
    subset: str


def resolve_requested_shards(
    input_root: Path,
    subsets: list[str] | None,
    input_shards: list[str] | None,
    input_manifests: list[str] | None,
) -> tuple[list[Path], dict[str, Any]]:
    requested = list(input_shards or [])
    manifest_paths = [Path(path).expanduser().resolve() for path in (input_manifests or [])]
    for manifest_path in manifest_paths:
        if not manifest_path.is_file():
            raise SystemExit(f"Input shard manifest not found: {manifest_path}")
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if entry and not entry.startswith("#"):
                requested.append(entry)

    if not requested:
        shards = discover_shards(input_root, subsets)
        return shards, {
            "mode": "discover",
            "subsets": sorted(subsets or []),
            "input_manifests": [],
            "input_shards": [],
        }

    shards: list[Path] = []
    seen: set[Path] = set()
    for entry in requested:
        path = Path(entry).expanduser()
        if not path.is_absolute():
            path = input_root / path
        path = path.resolve()
        if not path.is_file():
            raise SystemExit(f"Input shard not found: {path}")
        try:
            path.relative_to(input_root)
        except ValueError as exc:
            raise SystemExit(f"Input shard must be under --input-root: {path}") from exc
        if path not in seen:
            seen.add(path)
            shards.append(path)

    return shards, {
        "mode": "explicit",
        "subsets": sorted(subsets or []),
        "input_manifests": [str(path) for path in manifest_paths],
        "input_shards": [str(path.relative_to(input_root)) for path in shards],
    }


def source_units_from_shards(input_root: Path, shards: Iterable[Path]) -> list[InputUnit]:
    units = []
    for shard in shards:
        rel = str(shard.relative_to(input_root))
        units.append(
            InputUnit(
                path=shard,
                unit_relpath=rel,
                source_shard_relpath=rel,
                subset=infer_subset(input_root, shard),
            )
        )
    return units


class BoundaryMatcher:
    """Boundary-aware Aho-Corasick matcher over normalized text."""

    def __init__(self, terms: Iterable[str]) -> None:
        self.terms = sorted(set(terms))
        automaton = ahocorasick.Automaton()
        for term in self.terms:
            automaton.add_word(term, term)
        automaton.make_automaton()
        self.automaton = automaton

    def matches(self, text: str) -> Counter[str]:
        counts: Counter[str] = Counter()
        for end_index, term in self.automaton.iter(text):
            start_index = end_index - len(term) + 1
            left_ok = start_index == 0 or (
                not text[start_index - 1].isalnum() and text[start_index - 1] != "_"
            )
            right_index = end_index + 1
            right_ok = right_index == len(text) or (
                not text[right_index].isalnum() and text[right_index] != "_"
            )
            if left_ok and right_ok:
                counts[term] += 1
        return counts


def init_worker(
    config: dict[str, Any],
    source_mapping: dict[str, dict[str, Any]],
    target_topics: list[str],
    terms: list[str],
) -> None:
    global WORKER_CONFIG, WORKER_SOURCE_MAPPING, WORKER_TARGET_TOPICS
    global WORKER_CLASSIFIER, WORKER_MATCHER

    WORKER_CONFIG = config
    WORKER_SOURCE_MAPPING = source_mapping
    WORKER_TARGET_TOPICS = set(target_topics)
    WORKER_CLASSIFIER = build_topic_classifier(
        config.get("fasttext_model"),
        config.get("keyword_topic_map"),
    )
    WORKER_MATCHER = BoundaryMatcher(terms)


def flush_outputs(
    output_dir: Path,
    key: str,
    part_index: int,
    document_rows: list[dict[str, Any]],
    unmatched_rows: list[dict[str, Any]],
    rejected_rows: list[dict[str, Any]],
    sentence_rows: list[dict[str, Any]],
    posting_rows: list[dict[str, Any]],
) -> int:
    if not any((document_rows, unmatched_rows, rejected_rows, sentence_rows, posting_rows)):
        return part_index
    suffix = f"{key}-part-{part_index:06d}.parquet"
    write_parquet(document_rows, output_dir / "documents" / suffix)
    write_parquet(unmatched_rows, output_dir / "unmatched_documents" / suffix)
    write_parquet(rejected_rows, output_dir / "topic_rejected_documents" / suffix)
    write_parquet(sentence_rows, output_dir / "sentences" / suffix)
    write_parquet(posting_rows, output_dir / "sentence_postings" / suffix)
    document_rows.clear()
    unmatched_rows.clear()
    rejected_rows.clear()
    sentence_rows.clear()
    posting_rows.clear()
    return part_index + 1


def remove_incomplete_shard_outputs(output_dir: Path, key: str) -> int:
    removed = 0
    for dirname in SHARD_OUTPUT_DIRS:
        for path in (output_dir / dirname).glob(f"{key}-part-*.parquet"):
            path.unlink()
            removed += 1
    for path in (
        output_dir / "worker_vocab" / f"{key}.parquet",
        output_dir / "checkpoints" / f"{key}.progress.json",
    ):
        if path.exists():
            path.unlink()
            removed += 1
    return removed


@dataclass
class ShardRunState:
    shard: Path
    rel: str
    source_shard_relpath: str
    subset: str
    key: str
    stale_outputs_removed: int
    document_rows: list[dict[str, Any]] = field(default_factory=list)
    unmatched_rows: list[dict[str, Any]] = field(default_factory=list)
    rejected_rows: list[dict[str, Any]] = field(default_factory=list)
    sentence_rows: list[dict[str, Any]] = field(default_factory=list)
    posting_rows: list[dict[str, Any]] = field(default_factory=list)
    vocab_cf: Counter[str] = field(default_factory=Counter)
    vocab_sf: Counter[str] = field(default_factory=Counter)
    vocab_df: Counter[str] = field(default_factory=Counter)
    totals: Counter[str] = field(default_factory=Counter)
    part_index: int = 0
    started_at: float = field(default_factory=time.time)
    next_progress_at: float = 0.0
    read_done: bool = False
    in_flight: int = 0


def add_index_rows(
    row: dict[str, Any],
    text: str,
    match_counts: Counter[str],
    sentence_rows: list[dict[str, Any]],
    posting_rows: list[dict[str, Any]],
    vocab_cf: Counter[str],
    vocab_sf: Counter[str],
    vocab_df: Counter[str],
) -> tuple[int, int]:
    sentences_kept = 0
    postings_kept = 0
    doc_terms_seen: set[str] = set()
    for sentence_index, (char_start, char_end, sentence_text) in enumerate(split_sentences(text)):
        sentence_lower = normalize_text(sentence_text)
        sentence_match_counts = WORKER_MATCHER.matches(sentence_lower) if WORKER_MATCHER else Counter()
        sentence_rows.append(
            {
                "sentence_id": stable_sentence_id(
                    row["doc_id"],
                    sentence_index,
                    char_start,
                    char_end,
                    sentence_text,
                ),
                "doc_id": row["doc_id"],
                "sentence_index": sentence_index,
                "sentence_text": sentence_text,
                "sentence_lower": sentence_lower,
                "char_start": char_start,
                "char_end": char_end,
                "match_terms": sorted(sentence_match_counts),
                "match_counts": json.dumps(sentence_match_counts, sort_keys=True),
                "match_counts_json": json.dumps(sentence_match_counts, sort_keys=True),
            }
        )
        sentences_kept += 1
        token_counts = Counter(TOKEN_RE.findall(sentence_lower))
        doc_terms_seen.update(token_counts)
        sentence_id = sentence_rows[-1]["sentence_id"]
        for term, tf in sorted(token_counts.items()):
            posting_rows.append(
                {
                    "term": term,
                    "sentence_id": sentence_id,
                    "doc_id": row["doc_id"],
                    "tf": int(tf),
                }
            )
            postings_kept += 1
            vocab_cf[term] += int(tf)
            vocab_sf[term] += 1
    for term in doc_terms_seen:
        vocab_df[term] += 1
    row["match_terms"] = sorted(match_counts)
    row["match_counts"] = json.dumps(match_counts, sort_keys=True)
    row["match_counts_json"] = row["match_counts"]
    return sentences_kept, postings_kept


def process_record_batch(task: dict[str, Any]) -> dict[str, Any]:
    if WORKER_CONFIG is None or WORKER_CLASSIFIER is None or WORKER_MATCHER is None:
        raise RuntimeError("Topic/syntactic worker was not initialized.")

    rel = str(task.get("source_shard_relpath") or task["shard_relpath"])
    subset = str(task["subset"])
    mapping = WORKER_SOURCE_MAPPING.get(subset, {})
    text_column = mapping.get("text_column") or "text"
    split = mapping.get("split") or "train"
    source_doc_id_column = mapping.get("source_doc_id_column") or "id"
    metadata_columns = [
        item.strip()
        for item in (mapping.get("metadata_columns") or "id,doc,metadata").split(",")
        if item.strip()
    ]

    document_rows: list[dict[str, Any]] = []
    unmatched_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    sentence_rows: list[dict[str, Any]] = []
    posting_rows: list[dict[str, Any]] = []
    vocab_cf: Counter[str] = Counter()
    vocab_sf: Counter[str] = Counter()
    vocab_df: Counter[str] = Counter()

    docs_seen = docs_missing_text = 0
    topic_retained = topic_rejected = 0
    docs_matched = docs_unmatched = 0
    sentences_kept = postings_kept = 0

    for row_index, raw_line in task["records"]:
        record = json.loads(raw_line)
        docs_seen += 1

        raw_text = record.get(text_column)
        if raw_text is None:
            docs_missing_text += 1
            continue

        text = str(raw_text)
        topics = WORKER_CLASSIFIER.predict(
            text,
            top_k=WORKER_CONFIG["top_k"],
            min_score=WORKER_CONFIG["min_score"],
        )
        topic_labels = [str(row["label"]) for row in topics]
        target_topics = sorted(WORKER_TARGET_TOPICS.intersection(topic_labels))
        metadata = {
            column: record[column]
            for column in metadata_columns
            if column in record and record[column] is not None
        }
        output_row = {
            "doc_id": stable_doc_id(subset, split, rel, row_index, text),
            "text": text,
            "subset": subset,
            "split": split,
            "shard_id": rel,
            "row_index": row_index,
            "source_doc_id": (
                None
                if record.get(source_doc_id_column) is None
                else str(record.get(source_doc_id_column))
            ),
            "metadata_json": json.dumps(metadata, ensure_ascii=False, sort_keys=True, default=str),
            "topic_labels": topic_labels,
            "topic_scores_json": json.dumps(topics, ensure_ascii=False, sort_keys=True),
            "target_topics": target_topics,
            "topic_retained": bool(target_topics),
        }

        if not target_topics:
            output_row["retention_path"] = "topic_rejected"
            rejected_rows.append(output_row)
            topic_rejected += 1
        else:
            topic_retained += 1
            match_counts = WORKER_MATCHER.matches(normalize_text(text))
            if not match_counts:
                output_row["retention_path"] = "topic_unmatched"
                unmatched_rows.append(output_row)
                docs_unmatched += 1
            else:
                output_row["retention_path"] = "topic_lexical"
                new_sentences, new_postings = add_index_rows(
                    output_row,
                    text,
                    match_counts,
                    sentence_rows,
                    posting_rows,
                    vocab_cf,
                    vocab_sf,
                    vocab_df,
                )
                document_rows.append(output_row)
                docs_matched += 1
                sentences_kept += new_sentences
                postings_kept += new_postings

    return {
        "document_rows": document_rows,
        "unmatched_rows": unmatched_rows,
        "rejected_rows": rejected_rows,
        "sentence_rows": sentence_rows,
        "posting_rows": posting_rows,
        "vocab_cf": dict(vocab_cf),
        "vocab_sf": dict(vocab_sf),
        "vocab_df": dict(vocab_df),
        "docs_seen": docs_seen,
        "docs_missing_text": docs_missing_text,
        "topic_retained": topic_retained,
        "topic_rejected": topic_rejected,
        "docs_matched": docs_matched,
        "docs_unmatched": docs_unmatched,
        "sentences_kept": sentences_kept,
        "postings_kept": postings_kept,
    }


def iter_shard_tasks(
    shard: Path,
    input_root: Path,
    docs_per_task: int,
    max_docs_per_shard: int | None,
) -> Iterable[dict[str, Any]]:
    rel = str(shard.relative_to(input_root))
    yield from iter_input_unit_tasks(
        InputUnit(
            path=shard,
            unit_relpath=rel,
            source_shard_relpath=rel,
            subset=infer_subset(input_root, shard),
        ),
        docs_per_task,
        max_docs_per_shard,
    )


def iter_input_unit_tasks(
    unit: InputUnit,
    docs_per_task: int,
    max_docs_per_unit: int | None,
) -> Iterable[dict[str, Any]]:
    records: list[tuple[int, str]] = []
    docs_seen = 0
    with gzip.open(unit.path, "rt", encoding="utf-8") as f:
        for row_index, line in enumerate(f):
            raw_line = line.strip()
            if not raw_line:
                continue
            if max_docs_per_unit is not None and docs_seen >= max_docs_per_unit:
                break
            docs_seen += 1
            records.append((row_index, raw_line))
            if len(records) >= docs_per_task:
                yield {
                    "shard_relpath": unit.source_shard_relpath,
                    "source_shard_relpath": unit.source_shard_relpath,
                    "input_unit_relpath": unit.unit_relpath,
                    "subset": unit.subset,
                    "records": records,
                }
                records = []
    if records:
        yield {
            "shard_relpath": unit.source_shard_relpath,
            "source_shard_relpath": unit.source_shard_relpath,
            "input_unit_relpath": unit.unit_relpath,
            "subset": unit.subset,
            "records": records,
        }


def merge_batch_result(
    result: dict[str, Any],
    output_dir: Path,
    key: str,
    part_index: int,
    document_rows: list[dict[str, Any]],
    unmatched_rows: list[dict[str, Any]],
    rejected_rows: list[dict[str, Any]],
    sentence_rows: list[dict[str, Any]],
    posting_rows: list[dict[str, Any]],
    vocab_cf: Counter[str],
    vocab_sf: Counter[str],
    vocab_df: Counter[str],
    totals: Counter[str],
) -> int:
    document_rows.extend(result["document_rows"])
    unmatched_rows.extend(result["unmatched_rows"])
    rejected_rows.extend(result["rejected_rows"])
    sentence_rows.extend(result["sentence_rows"])
    posting_rows.extend(result["posting_rows"])
    vocab_cf.update(result["vocab_cf"])
    vocab_sf.update(result["vocab_sf"])
    vocab_df.update(result["vocab_df"])
    for name in (
        "docs_seen",
        "docs_missing_text",
        "topic_retained",
        "topic_rejected",
        "docs_matched",
        "docs_unmatched",
        "sentences_kept",
        "postings_kept",
    ):
        totals[name] += int(result.get(name, 0))

    if (
        len(document_rows)
        + len(unmatched_rows)
        + len(rejected_rows)
        + len(sentence_rows)
        >= WORKER_CONFIG["rows_per_file"]
    ):
        return flush_outputs(
            output_dir,
            key,
            part_index,
            document_rows,
            unmatched_rows,
            rejected_rows,
            sentence_rows,
            posting_rows,
        )
    return part_index


def shard_progress_payload(
    shard: Path,
    rel: str,
    key: str,
    status: str,
    part_index: int,
    totals: Counter[str],
    started_at: float,
) -> dict[str, Any]:
    return {
        "dataset": DATASET_ID,
        "shard": str(shard),
        "shard_relpath": rel,
        "shard_key": key,
        "status": status,
        "docs_seen": int(totals["docs_seen"]),
        "docs_missing_text": int(totals["docs_missing_text"]),
        "topic_retained": int(totals["topic_retained"]),
        "topic_rejected": int(totals["topic_rejected"]),
        "docs_matched": int(totals["docs_matched"]),
        "docs_unmatched": int(totals["docs_unmatched"]),
        "sentences_kept": int(totals["sentences_kept"]),
        "postings_kept": int(totals["postings_kept"]),
        "output_parts": part_index,
        "elapsed_seconds": round(time.time() - started_at, 3),
    }


def write_shard_progress(
    output_dir: Path,
    shard: Path,
    rel: str,
    key: str,
    status: str,
    part_index: int,
    totals: Counter[str],
    started_at: float,
) -> None:
    write_json(
        output_dir / "checkpoints" / f"{key}.progress.json",
        shard_progress_payload(shard, rel, key, status, part_index, totals, started_at),
    )


def prepare_input_unit_state(unit: InputUnit) -> ShardRunState | dict[str, Any]:
    if WORKER_CONFIG is None:
        raise RuntimeError("Topic/syntactic worker was not initialized.")

    output_dir = Path(WORKER_CONFIG["output_dir"])
    shard = unit.path
    rel = unit.unit_relpath
    key = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
    marker = output_dir / "checkpoints" / f"{key}.complete.json"
    if marker.exists():
        return {
            "dataset": DATASET_ID,
            "shard": str(shard),
            "shard_relpath": rel,
            "source_shard_relpath": unit.source_shard_relpath,
            "shard_key": key,
            "status": "skipped_complete",
        }
    stale_outputs_removed = remove_incomplete_shard_outputs(output_dir, key)
    state = ShardRunState(
        shard=shard,
        rel=rel,
        source_shard_relpath=unit.source_shard_relpath,
        subset=unit.subset,
        key=key,
        stale_outputs_removed=stale_outputs_removed,
    )
    state.next_progress_at = state.started_at
    write_shard_progress(
        output_dir,
        state.shard,
        state.rel,
        state.key,
        "running",
        state.part_index,
        state.totals,
        state.started_at,
    )
    return state


def prepare_shard_state(shard_text: str) -> ShardRunState | dict[str, Any]:
    if WORKER_CONFIG is None:
        raise RuntimeError("Topic/syntactic worker was not initialized.")
    input_root = Path(WORKER_CONFIG["input_root"])
    shard = Path(shard_text)
    rel = str(shard.relative_to(input_root))
    return prepare_input_unit_state(
        InputUnit(
            path=shard,
            unit_relpath=rel,
            source_shard_relpath=rel,
            subset=infer_subset(input_root, shard),
        )
    )


def iter_input_unit_task_events(
    units: Iterable[InputUnit],
    docs_per_task: int,
    max_docs_per_unit: int | None,
) -> Iterable[dict[str, Any]]:
    for unit in units:
        for task in iter_input_unit_tasks(unit, docs_per_task, max_docs_per_unit):
            yield {"type": "task", "task": task}
        yield {"type": "shard_done", "input_unit_relpath": unit.unit_relpath}


def start_task_reader(
    units: Iterable[InputUnit],
    docs_per_task: int,
    max_docs_per_unit: int | None,
    queue_depth: int,
) -> tuple["queue.Queue[dict[str, Any]]", threading.Thread]:
    task_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(1, queue_depth))

    def read_tasks() -> None:
        try:
            for event in iter_input_unit_task_events(
                units,
                docs_per_task,
                max_docs_per_unit,
            ):
                task_queue.put(event)
        except BaseException as exc:
            task_queue.put({"type": "error", "error": exc})
        finally:
            task_queue.put({"type": "all_done"})

    thread = threading.Thread(target=read_tasks, name="topic-syntactic-reader", daemon=True)
    thread.start()
    return task_queue, thread


def merge_result_into_state(
    result: dict[str, Any],
    output_dir: Path,
    state: ShardRunState,
) -> None:
    state.part_index = merge_batch_result(
        result,
        output_dir,
        state.key,
        state.part_index,
        state.document_rows,
        state.unmatched_rows,
        state.rejected_rows,
        state.sentence_rows,
        state.posting_rows,
        state.vocab_cf,
        state.vocab_sf,
        state.vocab_df,
        state.totals,
    )


def maybe_write_progress(output_dir: Path, state: ShardRunState, force: bool = False) -> None:
    if WORKER_CONFIG is None:
        raise RuntimeError("Topic/syntactic worker was not initialized.")
    now = time.time()
    if not force and now < state.next_progress_at:
        return
    write_shard_progress(
        output_dir,
        state.shard,
        state.rel,
        state.key,
        "running",
        state.part_index,
        state.totals,
        state.started_at,
    )
    state.next_progress_at = now + float(
        WORKER_CONFIG.get("progress_interval_seconds", DEFAULT_PROGRESS_INTERVAL_SECONDS)
    )


def finish_shard_state(output_dir: Path, state: ShardRunState) -> dict[str, Any]:
    marker = output_dir / "checkpoints" / f"{state.key}.complete.json"
    state.part_index = flush_outputs(
        output_dir,
        state.key,
        state.part_index,
        state.document_rows,
        state.unmatched_rows,
        state.rejected_rows,
        state.sentence_rows,
        state.posting_rows,
    )
    vocab_rows = [
        {
            "term": term,
            "collection_frequency": int(state.vocab_cf[term]),
            "sentence_frequency": int(state.vocab_sf[term]),
            "document_frequency": int(state.vocab_df[term]),
        }
        for term in sorted(state.vocab_cf)
    ]
    write_parquet(vocab_rows, output_dir / "worker_vocab" / f"{state.key}.parquet")

    summary = {
        "dataset": DATASET_ID,
        "shard": str(state.shard),
        "shard_relpath": state.rel,
        "source_shard_relpath": state.source_shard_relpath,
        "shard_key": state.key,
        "status": "complete",
        "stale_outputs_removed": state.stale_outputs_removed,
        "docs_seen": int(state.totals["docs_seen"]),
        "docs_missing_text": int(state.totals["docs_missing_text"]),
        "topic_retained": int(state.totals["topic_retained"]),
        "topic_rejected": int(state.totals["topic_rejected"]),
        "docs_matched": int(state.totals["docs_matched"]),
        "docs_unmatched": int(state.totals["docs_unmatched"]),
        "sentences_kept": int(state.totals["sentences_kept"]),
        "postings_kept": int(state.totals["postings_kept"]),
        "output_parts": state.part_index,
        "elapsed_seconds": round(time.time() - state.started_at, 3),
    }
    write_json(marker, summary)
    write_shard_progress(
        output_dir,
        state.shard,
        state.rel,
        state.key,
        "complete",
        state.part_index,
        state.totals,
        state.started_at,
    )
    return summary


def process_input_units(
    units: Iterable[InputUnit],
    executor: Executor | None = None,
    workers: int = 1,
) -> list[dict[str, Any]]:
    if WORKER_CONFIG is None:
        raise RuntimeError("Topic/syntactic worker was not initialized.")

    output_dir = Path(WORKER_CONFIG["output_dir"])
    summaries: list[dict[str, Any]] = []
    states_by_rel: dict[str, ShardRunState] = {}
    unit_list = list(units)
    for unit in unit_list:
        state_or_summary = prepare_input_unit_state(unit)
        if isinstance(state_or_summary, ShardRunState):
            states_by_rel[state_or_summary.rel] = state_or_summary
        else:
            summaries.append(state_or_summary)

    if not states_by_rel:
        return summaries

    docs_per_task = int(WORKER_CONFIG.get("docs_per_task", DEFAULT_DOCS_PER_TASK))
    max_docs_per_shard = WORKER_CONFIG.get("max_docs_per_shard")
    pending_tasks_per_worker = int(
        WORKER_CONFIG.get("pending_tasks_per_worker", DEFAULT_PENDING_TASKS_PER_WORKER)
    )
    max_pending = max(1, workers * pending_tasks_per_worker)
    task_queue, reader_thread = start_task_reader(
        [unit for unit in unit_list if unit.unit_relpath in states_by_rel],
        docs_per_task,
        max_docs_per_shard,
        queue_depth=max_pending,
    )
    completed_rels: set[str] = set()

    def mark_shard_done(rel: str) -> None:
        state = states_by_rel[rel]
        state.read_done = True
        if state.in_flight == 0 and rel not in completed_rels:
            summaries.append(finish_shard_state(output_dir, state))
            completed_rels.add(rel)

    if executor is None:
        reader_exhausted = False
        while not reader_exhausted:
            event = task_queue.get()
            event_type = event["type"]
            if event_type == "task":
                task = event["task"]
                state = states_by_rel[str(task.get("input_unit_relpath") or task["shard_relpath"])]
                result = process_record_batch(task)
                merge_result_into_state(result, output_dir, state)
                maybe_write_progress(output_dir, state)
            elif event_type == "shard_done":
                mark_shard_done(str(event["input_unit_relpath"]))
            elif event_type == "error":
                raise event["error"]
            elif event_type == "all_done":
                reader_exhausted = True
        reader_thread.join()
        return summaries

    pending: dict[Future[dict[str, Any]], ShardRunState] = {}
    reader_exhausted = False
    while pending or not reader_exhausted:
        while not reader_exhausted and len(pending) < max_pending:
            try:
                event = task_queue.get(timeout=0.05 if pending else None)
            except queue.Empty:
                break
            event_type = event["type"]
            if event_type == "task":
                task = event["task"]
                state = states_by_rel[str(task.get("input_unit_relpath") or task["shard_relpath"])]
                state.in_flight += 1
                pending[executor.submit(process_record_batch, task)] = state
            elif event_type == "shard_done":
                mark_shard_done(str(event["input_unit_relpath"]))
            elif event_type == "error":
                raise event["error"]
            elif event_type == "all_done":
                reader_exhausted = True
                break

        if not pending:
            continue

        done, _ = wait(set(pending), timeout=0.05, return_when=FIRST_COMPLETED)
        for future in done:
            state = pending.pop(future)
            state.in_flight -= 1
            merge_result_into_state(future.result(), output_dir, state)
            maybe_write_progress(output_dir, state)
            if state.read_done and state.in_flight == 0 and state.rel not in completed_rels:
                summaries.append(finish_shard_state(output_dir, state))
                completed_rels.add(state.rel)

    reader_thread.join()
    return summaries


def process_shards(
    shard_texts: Iterable[str],
    executor: Executor | None = None,
    workers: int = 1,
) -> list[dict[str, Any]]:
    if WORKER_CONFIG is None:
        raise RuntimeError("Topic/syntactic worker was not initialized.")
    input_root = Path(WORKER_CONFIG["input_root"])
    units = [
        InputUnit(
            path=Path(shard_text),
            unit_relpath=str(Path(shard_text).relative_to(input_root)),
            source_shard_relpath=str(Path(shard_text).relative_to(input_root)),
            subset=infer_subset(input_root, Path(shard_text)),
        )
        for shard_text in shard_texts
    ]
    return process_input_units(units, executor=executor, workers=workers)


def process_shard(
    shard_text: str,
    executor: Executor | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    summaries = process_shards([shard_text], executor=executor, workers=workers)
    if len(summaries) != 1:
        raise RuntimeError(f"Expected one shard summary, got {len(summaries)}.")
    return summaries[0]


def process_shards_one_per_worker(
    shard_texts: Iterable[str],
    executor: Executor | None = None,
) -> list[dict[str, Any]]:
    if executor is None:
        return [process_shard(shard_text) for shard_text in shard_texts]

    pending: set[Future[dict[str, Any]]] = {
        executor.submit(process_shard, shard_text) for shard_text in shard_texts
    }
    summaries: list[dict[str, Any]] = []
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            summaries.append(future.result())
    return summaries


def main() -> None:
    global WORKER_CONFIG

    parser = argparse.ArgumentParser(
        description="Run topic prefiltering and syntactic matching in one corpus pass."
    )
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--topic-collection", required=True)
    parser.add_argument("--vocabulary", required=True, help="Post-filtered query-entity vocabulary JSONL.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subset", action="append")
    parser.add_argument(
        "--input-shard",
        action="append",
        help="Specific corpus shard to process. May be repeated; relative paths are resolved under --input-root.",
    )
    parser.add_argument(
        "--input-manifest",
        action="append",
        help="Text file listing corpus shards to process, one absolute or input-root-relative path per line.",
    )
    parser.add_argument("--fasttext-model", help="Path to WebOrganizer fastText model.bin.")
    parser.add_argument("--keyword-topic-map", help="Small JSON keyword topic map for smoke tests.")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--max-target-topics",
        type=int,
        default=11,
        help="Use only the top N topics from the topic collection as the target signature. Defaults to 11.",
    )
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--rows-per-file", type=int, default=5_000)
    parser.add_argument(
        "--docs-per-task",
        type=int,
        default=DEFAULT_DOCS_PER_TASK,
        help="Number of source documents per worker task. Smaller values improve load balancing inside large shards.",
    )
    parser.add_argument(
        "--progress-interval-seconds",
        type=float,
        default=DEFAULT_PROGRESS_INTERVAL_SECONDS,
        help="Seconds between per-shard progress checkpoint updates.",
    )
    parser.add_argument(
        "--pending-tasks-per-worker",
        type=int,
        default=DEFAULT_PENDING_TASKS_PER_WORKER,
        help="Bound submitted-but-unmerged worker tasks to workers times this value.",
    )
    parser.add_argument("--max-docs-per-shard", type=int)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--parallelism-mode",
        choices=("shard", "batch"),
        default="shard",
        help=(
            "Use shard to assign one source .json.gz shard per worker. "
            "Use batch to split shards into parent-read batches for small shard counts."
        ),
    )
    parser.add_argument(
        "--multiprocessing-start-method",
        choices=("spawn", "forkserver", "fork"),
        default=DEFAULT_MULTIPROCESSING_START_METHOD,
        help="Start method for shard workers. Defaults to spawn to avoid fork-related native-library deadlocks.",
    )
    args = parser.parse_args()
    if args.rows_per_file < 1:
        raise SystemExit("--rows-per-file must be at least 1.")
    if args.docs_per_task < 1:
        raise SystemExit("--docs-per-task must be at least 1.")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1.")
    if args.progress_interval_seconds <= 0:
        raise SystemExit("--progress-interval-seconds must be greater than 0.")
    if args.pending_tasks_per_worker < 1:
        raise SystemExit("--pending-tasks-per-worker must be at least 1.")

    input_root = Path(args.input_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    for dirname in (
        "documents",
        "unmatched_documents",
        "topic_rejected_documents",
        "sentences",
        "sentence_postings",
        "worker_vocab",
        "manifests",
        "checkpoints",
    ):
        (output_dir / dirname).mkdir(parents=True, exist_ok=True)

    topic_collection_path = resolve_topic_collection_path(Path(args.topic_collection), args.top_k)
    target_topics, available_target_topics = load_target_topics(
        topic_collection_path,
        max_topics=args.max_target_topics,
    )
    if not target_topics:
        raise SystemExit("Topic collection has no topics.")

    terms = load_vocabulary_terms(Path(args.vocabulary).expanduser())
    if not terms:
        raise SystemExit("Vocabulary has no retained search terms.")

    source_mapping: dict[str, dict[str, Any]] = {}
    with SOURCE_MAPPING_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            source_mapping[row["subset"]] = row

    shards, input_selection = resolve_requested_shards(
        input_root,
        args.subset,
        args.input_shard,
        args.input_manifest,
    )
    if not shards:
        subset_note = f" for subsets {','.join(args.subset)}" if args.subset else ""
        raise SystemExit(
            f"No supported .json.gz corpus shards found below {input_root}{subset_note}. "
            "Expected files like data/wiki/*.json.gz."
        )
    units = source_units_from_shards(input_root, shards)

    pending_units = []
    for unit in units:
        key = hashlib.sha1(unit.unit_relpath.encode("utf-8")).hexdigest()[:16]
        if not (output_dir / "checkpoints" / f"{key}.complete.json").exists():
            pending_units.append(unit)

    config = {
        "input_root": str(input_root),
        "output_dir": str(output_dir),
        "fasttext_model": args.fasttext_model,
        "keyword_topic_map": args.keyword_topic_map,
        "top_k": args.top_k,
        "min_score": args.min_score,
        "rows_per_file": args.rows_per_file,
        "docs_per_task": args.docs_per_task,
        "pending_tasks_per_worker": args.pending_tasks_per_worker,
        "progress_interval_seconds": args.progress_interval_seconds,
        "max_docs_per_shard": args.max_docs_per_shard,
    }
    started_at = time.time()
    if not pending_units:
        workers = 1
    elif args.parallelism_mode == "shard":
        workers = max(1, min(args.workers, len(pending_units)))
    else:
        workers = max(1, args.workers)
    write_json(
        output_dir / "manifests" / "run.started.json",
        {
            "dataset": DATASET_ID,
            "input_root": str(input_root),
            "topic_collection": str(topic_collection_path.resolve()),
            "vocabulary": str(Path(args.vocabulary).expanduser().resolve()),
            "target_topic_selection": {
                "available_topics": available_target_topics,
                "max_target_topics": args.max_target_topics,
                "selected_topics": len(target_topics),
            },
            "target_topics": sorted(target_topics),
            "vocabulary_terms": len(terms),
            "input_selection": input_selection,
            "workers": workers,
            "parallelism_mode": args.parallelism_mode,
            "multiprocessing_start_method": args.multiprocessing_start_method,
            "rows_per_file": args.rows_per_file,
            "docs_per_task": args.docs_per_task,
            "pending_tasks_per_worker": args.pending_tasks_per_worker,
            "progress_interval_seconds": args.progress_interval_seconds,
            "shards_total": len(units),
            "shards_pending": len(pending_units),
            "input_units_total": len(units),
            "input_units_pending": len(pending_units),
            "status": "running",
            "started_at_unix": started_at,
        },
    )
    if workers == 1:
        init_worker(config, source_mapping, target_topics, sorted(terms))
        if args.parallelism_mode == "shard":
            summaries = process_shards_one_per_worker([str(unit.path) for unit in pending_units])
        else:
            summaries = process_input_units(pending_units, workers=workers)
    else:
        WORKER_CONFIG = config
        summaries = []
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=init_worker,
                initargs=(config, source_mapping, target_topics, sorted(terms)),
                mp_context=mp.get_context(args.multiprocessing_start_method),
            ) as executor:
                if args.parallelism_mode == "shard":
                    summaries = process_shards_one_per_worker(
                        [str(unit.path) for unit in pending_units],
                        executor=executor,
                    )
                else:
                    summaries = process_input_units(
                        pending_units,
                        executor=executor,
                        workers=workers,
                    )
        except PermissionError as exc:
            print(f"Process pool unavailable ({exc}); falling back to one worker.", file=sys.stderr)
            workers = 1
            init_worker(config, source_mapping, target_topics, sorted(terms))
            if args.parallelism_mode == "shard":
                summaries = process_shards_one_per_worker([str(unit.path) for unit in pending_units])
            else:
                summaries = process_input_units(pending_units, workers=workers)

    if summaries:
        with (output_dir / "manifests" / "shards.jsonl").open("a", encoding="utf-8") as f:
            for summary in sorted(summaries, key=lambda row: row["shard_relpath"]):
                f.write(json.dumps(summary, sort_keys=True) + "\n")

    completed_totals: Counter[str] = Counter()
    for marker in sorted((output_dir / "checkpoints").glob("*.complete.json")):
        summary = json.loads(marker.read_text(encoding="utf-8"))
        for name in (
            "docs_seen",
            "docs_missing_text",
            "topic_retained",
            "topic_rejected",
            "docs_matched",
            "docs_unmatched",
            "sentences_kept",
            "postings_kept",
        ):
            completed_totals[name] += int(summary.get(name, 0))

    write_json(
        output_dir / "manifests" / "run.json",
        {
            "dataset": DATASET_ID,
            "input_root": str(input_root),
            "topic_collection": str(topic_collection_path.resolve()),
            "vocabulary": str(Path(args.vocabulary).expanduser().resolve()),
            "target_topic_selection": {
                "available_topics": available_target_topics,
                "max_target_topics": args.max_target_topics,
                "selected_topics": len(target_topics),
            },
            "target_topics": sorted(target_topics),
            "vocabulary_terms": len(terms),
            "input_selection": input_selection,
            "workers": workers,
            "parallelism_mode": args.parallelism_mode,
            "multiprocessing_start_method": args.multiprocessing_start_method,
            "rows_per_file": args.rows_per_file,
            "docs_per_task": args.docs_per_task,
            "pending_tasks_per_worker": args.pending_tasks_per_worker,
            "progress_interval_seconds": args.progress_interval_seconds,
            "shards_total": len(units),
            "shards_complete": len(list((output_dir / "checkpoints").glob("*.complete.json"))),
            "input_units_total": len(units),
            "docs_seen": int(completed_totals["docs_seen"]),
            "docs_missing_text": int(completed_totals["docs_missing_text"]),
            "topic_retained": int(completed_totals["topic_retained"]),
            "topic_rejected": int(completed_totals["topic_rejected"]),
            "docs_matched": int(completed_totals["docs_matched"]),
            "docs_unmatched": int(completed_totals["docs_unmatched"]),
            "sentences_kept": int(completed_totals["sentences_kept"]),
            "postings_kept": int(completed_totals["postings_kept"]),
            "elapsed_seconds": round(time.time() - started_at, 3),
        },
    )
    write_jsonl(output_dir / "manifests" / "target_topics.jsonl", [{"topic": topic} for topic in sorted(target_topics)])
    print(
        f"Topic/syntactic pass matched {int(completed_totals['docs_matched'])}/"
        f"{int(completed_totals['topic_retained'])} topic-retained documents "
        f"from {int(completed_totals['docs_seen'])} seen documents under {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
