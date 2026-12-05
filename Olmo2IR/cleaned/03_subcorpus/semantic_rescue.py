#!/usr/bin/env python
"""Rescue unmatched topic-retained documents with first-sentence embeddings."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pyarrow.parquet as pq

from olmo2ir.embedding_models import DEFAULT_EMBEDDING_MODEL, ensure_sentence_transformer_model
from olmo2ir.normalization import normalize_text
from olmo2ir.pipeline_utils import TOKEN_RE, first_sentence, hash_embedding, split_sentences, stable_sentence_id, write_json, write_parquet

WORKER_LEXICAL_DIR: Path | None = None
WORKER_OUTPUT_DIR: Path | None = None
WORKER_CODEBOOK_VECTORS: np.ndarray | None = None
WORKER_MODEL = None
WORKER_HASH_DIM: int | None = None
WORKER_DEVICE: str | None = None
WORKER_THRESHOLD = 0.0
WORKER_BATCH_SIZE = 64
WORKER_ROWS_PER_FILE = 50_000
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"


def normalize_device(device: str) -> str:
    item = device.strip()
    return f"cuda:{item}" if item.isdigit() else item


def parse_embedding_devices(values: list[str] | None) -> list[str]:
    devices = []
    for value in values or []:
        for item in value.split(","):
            stripped = item.strip()
            if stripped:
                devices.append(normalize_device(stripped))
    return devices


def visible_cuda_devices_from_env() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible or visible in {"-1", "NoDevFiles"}:
        return []
    return [f"cuda:{index}" for index, item in enumerate(visible.split(",")) if item.strip()]


def effective_worker_count(
    requested_workers: int,
    pending_count: int,
    devices: list[str],
    hash_dim: int | None,
) -> int:
    if pending_count < 1:
        return 1
    workers = min(requested_workers, pending_count)
    if devices and hash_dim is None:
        workers = min(workers, len(devices))
    return max(1, workers)


def init_worker(
    lexical_dir_text: str,
    output_dir_text: str,
    codebook_text: str,
    embedding_model: str | None,
    hash_dim: int | None,
    threshold: float,
    batch_size: int,
    rows_per_file: int,
    device: str | None = None,
    device_queue: Any | None = None,
) -> None:
    global WORKER_LEXICAL_DIR, WORKER_OUTPUT_DIR, WORKER_CODEBOOK_VECTORS, WORKER_MODEL
    global WORKER_HASH_DIM, WORKER_DEVICE, WORKER_THRESHOLD, WORKER_BATCH_SIZE, WORKER_ROWS_PER_FILE

    WORKER_LEXICAL_DIR = Path(lexical_dir_text)
    WORKER_OUTPUT_DIR = Path(output_dir_text)
    WORKER_HASH_DIM = hash_dim
    WORKER_DEVICE = device_queue.get() if device_queue is not None else device
    WORKER_THRESHOLD = threshold
    WORKER_BATCH_SIZE = batch_size
    WORKER_ROWS_PER_FILE = rows_per_file

    codebook_payload = np.load(Path(codebook_text), allow_pickle=False)
    codebook_vectors = codebook_payload["vectors"].astype(np.float32)
    if codebook_vectors.ndim != 2 or codebook_vectors.shape[0] == 0:
        raise SystemExit("Codebook must contain at least one 2D vector.")
    norms = np.linalg.norm(codebook_vectors, axis=1, keepdims=True)
    WORKER_CODEBOOK_VECTORS = codebook_vectors / np.where(norms == 0, 1, norms)

    if hash_dim is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SystemExit("Install sentence-transformers to use --embedding-model.") from exc
        kwargs = {"device": WORKER_DEVICE} if WORKER_DEVICE else {}
        WORKER_MODEL = SentenceTransformer(embedding_model, **kwargs)


def process_source(path_text: str) -> dict:
    if WORKER_LEXICAL_DIR is None or WORKER_OUTPUT_DIR is None:
        raise RuntimeError("Semantic-rescue worker was not initialized.")
    if WORKER_CODEBOOK_VECTORS is None:
        raise RuntimeError("Semantic-rescue codebook was not initialized.")

    path = Path(path_text)
    rel = str(path.relative_to(WORKER_LEXICAL_DIR))
    key = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
    marker = WORKER_OUTPUT_DIR / "checkpoints" / f"{key}.complete.json"
    if marker.exists():
        return {
            "source_file": str(path),
            "source_relpath": rel,
            "source_key": key,
            "device": WORKER_DEVICE,
            "status": "skipped_complete",
        }

    rows = pq.read_table(path).to_pylist()
    invalid_rows = [
        index
        for index, row in enumerate(rows)
        if row.get("retention_path") != "topic_unmatched" or row.get("topic_retained") is not True
    ]
    if invalid_rows:
        raise SystemExit(
            "Semantic rescue only accepts topic-retained documents that failed lexical matching. "
            f"Found invalid rows in {path}: {invalid_rows[:10]}"
        )
    if not rows:
        summary = {
            "source_file": str(path),
            "source_relpath": rel,
            "source_key": key,
            "device": WORKER_DEVICE,
            "status": "complete",
            "docs_seen": 0,
            "docs_rescued": 0,
            "docs_rejected": 0,
            "sentences_kept": 0,
            "postings_kept": 0,
            "output_parts": 0,
        }
        write_json(marker, summary)
        return summary

    texts = [first_sentence(str(row["text"])) for row in rows]
    if WORKER_HASH_DIM:
        doc_vectors = np.vstack([hash_embedding(text, WORKER_HASH_DIM) for text in texts]).astype(np.float32)
    elif WORKER_MODEL is not None:
        doc_vectors = WORKER_MODEL.encode(
            texts,
            batch_size=WORKER_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
    else:
        raise RuntimeError("Embedding model was not initialized.")
    if doc_vectors.shape[1] != WORKER_CODEBOOK_VECTORS.shape[1]:
        raise SystemExit(
            f"Document vector dimension {doc_vectors.shape[1]} does not match codebook dimension {WORKER_CODEBOOK_VECTORS.shape[1]}."
        )

    accepted_rows: list[dict] = []
    rejected_rows: list[dict] = []
    sentence_rows: list[dict] = []
    posting_rows: list[dict] = []
    part_index = sentences_kept = postings_kept = docs_rescued = docs_rejected = 0

    for index, row in enumerate(rows):
        scores = WORKER_CODEBOOK_VECTORS @ doc_vectors[index]
        best_index = int(np.argmax(scores)) if len(scores) else -1
        best_score = float(scores[best_index]) if best_index >= 0 else 0.0
        row["semantic_score"] = best_score
        row["semantic_codebook_index"] = best_index if best_index >= 0 else None
        row["semantic_signature"] = texts[index]
        if best_score < WORKER_THRESHOLD:
            row["retention_path"] = "semantic_rejected"
            rejected_rows.append(row)
            docs_rejected += 1
            continue
        row["retention_path"] = "semantic_rescue"
        accepted_rows.append(row)
        docs_rescued += 1
        for sentence_index, (char_start, char_end, sentence_text) in enumerate(split_sentences(str(row["text"]))):
            sentence_lower = normalize_text(sentence_text)
            sentence_id = stable_sentence_id(row["doc_id"], sentence_index, char_start, char_end, sentence_text)
            sentence_rows.append(
                {
                    "sentence_id": sentence_id,
                    "doc_id": row["doc_id"],
                    "sentence_index": sentence_index,
                    "sentence_text": sentence_text,
                    "sentence_lower": sentence_lower,
                    "char_start": char_start,
                    "char_end": char_end,
                    "match_terms": [],
                    "match_counts": "{}",
                    "match_counts_json": "{}",
                }
            )
            sentences_kept += 1
            for term, tf in sorted(Counter(TOKEN_RE.findall(sentence_lower)).items()):
                posting_rows.append({"term": term, "sentence_id": sentence_id, "doc_id": row["doc_id"], "tf": int(tf)})
                postings_kept += 1
        if len(accepted_rows) + len(rejected_rows) + len(sentence_rows) >= WORKER_ROWS_PER_FILE:
            suffix = f"{key}-part-{part_index:06d}.parquet"
            write_parquet(accepted_rows, WORKER_OUTPUT_DIR / "documents" / suffix)
            write_parquet(rejected_rows, WORKER_OUTPUT_DIR / "rejected_documents" / suffix)
            write_parquet(sentence_rows, WORKER_OUTPUT_DIR / "sentences" / suffix)
            write_parquet(posting_rows, WORKER_OUTPUT_DIR / "sentence_postings" / suffix)
            accepted_rows.clear()
            rejected_rows.clear()
            sentence_rows.clear()
            posting_rows.clear()
            part_index += 1

    suffix = f"{key}-part-{part_index:06d}.parquet"
    write_parquet(accepted_rows, WORKER_OUTPUT_DIR / "documents" / suffix)
    write_parquet(rejected_rows, WORKER_OUTPUT_DIR / "rejected_documents" / suffix)
    write_parquet(sentence_rows, WORKER_OUTPUT_DIR / "sentences" / suffix)
    write_parquet(posting_rows, WORKER_OUTPUT_DIR / "sentence_postings" / suffix)
    summary = {
        "source_file": str(path),
        "source_relpath": rel,
        "source_key": key,
        "device": WORKER_DEVICE,
        "status": "complete",
        "docs_seen": len(rows),
        "docs_rescued": docs_rescued,
        "docs_rejected": docs_rejected,
        "sentences_kept": sentences_kept,
        "postings_kept": postings_kept,
        "output_parts": part_index + 1,
    }
    write_json(marker, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic rescue for lexically unmatched documents.")
    parser.add_argument("--lexical-output", required=True)
    parser.add_argument("--codebook", required=True, help="Path to codebook_vectors.npz.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"SentenceTransformers model name/path. Defaults to {DEFAULT_EMBEDDING_MODEL}.",
    )
    parser.add_argument("--hash-dim", type=int, help="Use deterministic hashed vectors for smoke tests.")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rows-per-file", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--device",
        action="append",
        help=(
            "SentenceTransformer device for semantic-rescue workers. "
            "Repeat or comma-separate, e.g. cuda:0,cuda:1. Numeric values are treated as CUDA indexes."
        ),
    )
    parser.add_argument(
        "--multiprocessing-start-method",
        choices=("spawn", "forkserver", "fork"),
        default=DEFAULT_MULTIPROCESSING_START_METHOD,
        help="Start method for input-file workers. Defaults to spawn to avoid fork-related native-library deadlocks.",
    )
    args = parser.parse_args()

    lexical_dir = Path(args.lexical_output).expanduser().resolve()
    codebook_path = Path(args.codebook).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    for dirname in ("checkpoints", "documents", "rejected_documents", "sentences", "sentence_postings", "manifests"):
        (output_dir / dirname).mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    vector_model = f"hash-dim-{args.hash_dim}" if args.hash_dim else args.embedding_model
    model_preflight = None if args.hash_dim else ensure_sentence_transformer_model(args.embedding_model)
    embedding_model_for_workers = args.embedding_model if args.hash_dim else model_preflight["path"]
    devices = parse_embedding_devices(args.device)
    if not devices and args.hash_dim is None:
        devices = visible_cuda_devices_from_env()

    input_paths = sorted((lexical_dir / "unmatched_documents").glob("*.parquet"))
    pending_paths = []
    for path in input_paths:
        rel = str(path.relative_to(lexical_dir))
        key = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
        if not (output_dir / "checkpoints" / f"{key}.complete.json").exists():
            pending_paths.append(path)

    workers = effective_worker_count(args.workers, len(pending_paths), devices, args.hash_dim)
    init_args = (
        str(lexical_dir),
        str(output_dir),
        str(codebook_path),
        embedding_model_for_workers,
        args.hash_dim,
        args.threshold,
        args.batch_size,
        args.rows_per_file,
    )
    if workers == 1:
        init_worker(*init_args, device=devices[0] if devices and args.hash_dim is None else None)
        summaries = [process_source(str(path)) for path in pending_paths]
    else:
        summaries = []
        mp_context = mp.get_context(args.multiprocessing_start_method)
        device_queue = None
        if devices and args.hash_dim is None:
            device_queue = mp_context.Queue()
            for device in devices[:workers]:
                device_queue.put(device)
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=init_worker,
                initargs=(*init_args, None, device_queue),
                mp_context=mp_context,
            ) as executor:
                future_to_path = {executor.submit(process_source, str(path)): path for path in pending_paths}
                for future in as_completed(future_to_path):
                    summaries.append(future.result())
        except PermissionError as exc:
            print(f"Process pool unavailable ({exc}); falling back to one worker.", file=sys.stderr)
            workers = 1
            init_worker(*init_args, device=devices[0] if devices and args.hash_dim is None else None)
            summaries = [process_source(str(path)) for path in pending_paths]

    if summaries:
        with (output_dir / "manifests" / "sources.jsonl").open("a", encoding="utf-8") as f:
            for summary in sorted(summaries, key=lambda row: row["source_relpath"]):
                f.write(json.dumps(summary, sort_keys=True) + "\n")

    completed_totals: Counter[str] = Counter()
    for marker in sorted((output_dir / "checkpoints").glob("*.complete.json")):
        summary = json.loads(marker.read_text(encoding="utf-8"))
        for name in ("docs_seen", "docs_rescued", "docs_rejected", "sentences_kept", "postings_kept"):
            completed_totals[name] += int(summary.get(name, 0))

    write_json(
        output_dir / "manifests" / "run.json",
        {
            "lexical_output": str(lexical_dir),
            "codebook": str(codebook_path),
            "vector_model": vector_model,
            "model_preflight": model_preflight,
            "threshold": args.threshold,
            "batch_size": args.batch_size,
            "rows_per_file": args.rows_per_file,
            "workers": workers,
            "devices": devices,
            "multiprocessing_start_method": args.multiprocessing_start_method,
            "input_document_filter": "lexical_output/unmatched_documents/*.parquet with retention_path=topic_unmatched",
            "input_files": len(input_paths),
            "input_files_complete": len(list((output_dir / "checkpoints").glob("*.complete.json"))),
            "docs_seen": int(completed_totals["docs_seen"]),
            "docs_rescued": int(completed_totals["docs_rescued"]),
            "docs_rejected": int(completed_totals["docs_rejected"]),
            "sentences_kept": int(completed_totals["sentences_kept"]),
            "postings_kept": int(completed_totals["postings_kept"]),
            "elapsed_seconds": round(time.time() - started_at, 3),
        },
    )
    print(f"Semantic rescue accepted documents under {output_dir}")


if __name__ == "__main__":
    main()
