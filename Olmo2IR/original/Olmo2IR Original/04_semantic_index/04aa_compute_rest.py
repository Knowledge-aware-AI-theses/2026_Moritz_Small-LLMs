#!/usr/bin/env python
"""
Stage A recovery:
Embed only the parts of documents that were truncated by the original
Stage-A embedding pass.

The original Stage-A embedding is assumed to represent the first model
input window of each document.

Recovery chunks use overlapping token windows and are written separately
from the original Stage-A embeddings.

Output per partition:

    <output-dir>/<partition-stem>/
        recovery_embeddings.npz
        manifest_stageA_recovery.json

The NPZ contains:
    vectors
    doc_ids
    chunk_ids
    token_starts
    token_ends
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OVERLAP = 64
DEFAULT_BATCH_SIZE = 2048
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"

WORKER_MODEL = None
WORKER_BATCH_SIZE = DEFAULT_BATCH_SIZE
WORKER_DEVICE = None


# ---------------------------------------------------------------------------
# GPU worker
# ---------------------------------------------------------------------------

def init_embedding_worker(
    embedding_model_path: str,
    batch_size: int,
    device_queue: Any,
    torch_dtype: str,
    tokenizer_threads: int,
) -> None:

    global WORKER_MODEL
    global WORKER_BATCH_SIZE
    global WORKER_DEVICE

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(max(1, tokenizer_threads))

    WORKER_BATCH_SIZE = batch_size
    WORKER_DEVICE = device_queue.get()

    import torch

    model_kwargs = {
        "device": WORKER_DEVICE,
    }

    if torch_dtype != "float32":
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[torch_dtype]

        model_kwargs["model_kwargs"] = {"torch_dtype": dtype}

    WORKER_MODEL = SentenceTransformer(embedding_model_path, **model_kwargs)

    print(
        f"[recovery-worker] pid={os.getpid()} "
        f"device={WORKER_DEVICE} "
        f"max_seq_length={WORKER_MODEL.max_seq_length} "
        f"embedding_dim={WORKER_MODEL.get_embedding_dimension()} "
        f"dtype={next(WORKER_MODEL.parameters()).dtype} "
        f"tokenizer_threads={tokenizer_threads}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Special-token handling (version-robust)
# ---------------------------------------------------------------------------

def add_special_tokens(tokenizer, content_ids: list[int]) -> dict[str, list[int]]:
    """
    Wrap already-tokenized content ids with the model's normal special
    tokens (e.g. [CLS] ... [SEP]), without depending on
    `PreTrainedTokenizerBase.prepare_for_model`.

    transformers>=5 removed `prepare_for_model` from the "fast"
    (tokenizers-library-backed) tokenizer classes, e.g. the current
    `BertTokenizer`; it now only exists on the legacy slow implementation.
    This helper works with both, and with the transformers>=5 fast path.
    """

    if hasattr(tokenizer, "prepare_for_model"):
        prepared = tokenizer.prepare_for_model(
            content_ids,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
        )
        return {"input_ids": prepared["input_ids"]}

    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        return {"input_ids": tokenizer.build_inputs_with_special_tokens(content_ids)}

    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    if cls_id is not None and sep_id is not None:
        input_ids = [cls_id] + content_ids + [sep_id]
    elif bos_id is not None and eos_id is not None:
        input_ids = [bos_id] + content_ids + [eos_id]
    else:
        raise RuntimeError(
            "Tokenizer exposes neither prepare_for_model / "
            "build_inputs_with_special_tokens nor a recognizable "
            "cls/sep or bos/eos special-token pair; cannot safely "
            "add special tokens for this model."
        )

    expected = len(content_ids) + tokenizer.num_special_tokens_to_add(pair=False)

    if len(input_ids) != expected:
        raise RuntimeError(
            f"Special-token fallback produced {len(input_ids)} ids, "
            f"expected {expected}. This model's special-token layout "
            "does not match the assumed single [CLS]/.../[SEP] or "
            "[BOS]/.../[EOS] structure - extend add_special_tokens() "
            "for this tokenizer before using it here."
        )

    return {"input_ids": input_ids}


# ---------------------------------------------------------------------------
# Exact token-window construction
# ---------------------------------------------------------------------------

def make_recovery_chunks(text: str, overlap: int) -> list[tuple[list[int], int, int]]:
    """
    Tokenize the complete document without truncation and create only the
    windows after the first model window.

    Returns:
        [(input_ids, token_start, token_end), ...]
    """

    tokenizer = WORKER_MODEL.tokenizer

    max_seq_length = WORKER_MODEL.max_seq_length

    if max_seq_length is None:
        raise RuntimeError(
            "Model does not expose max_seq_length; cannot safely "
            "construct recovery windows."
        )

    # How many special tokens does this model add?
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

    content_window = max_seq_length - special_tokens

    if content_window <= 0:
        raise RuntimeError(
            f"Invalid content window: max_seq_length={max_seq_length}, "
            f"special_tokens={special_tokens}"
        )

    if overlap >= content_window:
        raise ValueError(
            f"overlap={overlap} must be smaller than "
            f"content_window={content_window}"
        )

    # Tokenize WITHOUT truncation and WITHOUT special tokens.
    encoded = tokenizer(text, add_special_tokens=False, truncation=False, return_attention_mask=False,)

    token_ids = encoded["input_ids"]
    n_tokens = len(token_ids)

    # The original Stage A already processed this part.
    if n_tokens <= content_window:
        return []

    stride = content_window - overlap

    chunks = []

    # Start at the first position that contains previously-unembedded
    # material, while retaining the requested overlap.
    start = content_window - overlap

    while start < n_tokens:
        end = min(start + content_window, n_tokens)

        content_ids = token_ids[start:end]

        # Add exactly the model's normal special tokens.
        prepared = add_special_tokens(tokenizer, content_ids)

        chunks.append((prepared["input_ids"], start, end))

        if end >= n_tokens:
            break

        start += stride

    return chunks


def prepare_batch(chunks: list[tuple[list[int], int, int]]) -> tuple[dict[str, Any], list[int], list[int]]:

    tokenizer = WORKER_MODEL.tokenizer

    features = [
        {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
        }
        for input_ids, _, _ in chunks
    ]

    # Some BERT-family tokenizers/models use token_type_ids.
    # tokenizer.pad() handles the correct tensor shape and padding.
    batch = tokenizer.pad(features, padding=True, return_tensors="pt")

    token_starts = [start for _, start, _ in chunks]
    token_ends = [end for _, _, end in chunks]

    return batch, token_starts, token_ends


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_recovery_chunks(
    chunk_records: list[dict[str, Any]],
) -> dict[str, Any]:

    """
    chunk_records:

        {
            "doc_id": ...,
            "chunk_id": ...,
            "input_ids": ...,
            "token_start": ...,
            "token_end": ...
        }
    """

    import torch

    if not chunk_records:
        return {
            "vectors": np.empty(
                (0, WORKER_MODEL.get_embedding_dimension()),
                dtype=np.float32,
            ),
            "doc_ids": [],
            "chunk_ids": [],
            "token_starts": np.empty(0, dtype=np.int64),
            "token_ends": np.empty(0, dtype=np.int64),
        }

    # Sort by input length to minimize padding.
    order = sorted(range(len(chunk_records)), key=lambda i: len(chunk_records[i]["input_ids"]))

    sorted_records = [chunk_records[i] for i in order]

    batches = [
        sorted_records[start:start + WORKER_BATCH_SIZE]
        for start in range(
            0,
            len(sorted_records),
            WORKER_BATCH_SIZE,
        )
    ]

    tokenized_queue: queue.Queue = queue.Queue(maxsize=2)
    tokenize_error: list[BaseException] = []

    def prepare_thread() -> None:
        try:
            for records in batches:
                chunks = [
                    (r["input_ids"], r["token_start"], r["token_end"])
                    for r in records
                ]

                batch, starts, ends = prepare_batch(chunks)

                tokenized_queue.put((batch, starts, ends))

        except BaseException as exc:
            tokenize_error.append(exc)

        finally:
            tokenized_queue.put(None)

    thread = threading.Thread(
        target=prepare_thread,
        daemon=True,
    )
    thread.start()

    device = WORKER_MODEL.device

    vector_chunks = []
    output_doc_ids = []
    output_chunk_ids = []
    output_starts = []
    output_ends = []

    while True:

        item = tokenized_queue.get()

        if item is None:
            break

        batch, starts, ends = item

        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        with torch.no_grad():
            output = WORKER_MODEL.forward(batch)

        vectors = torch.nn.functional.normalize(output["sentence_embedding"], p=2, dim=1)

        vector_chunks.append(vectors.float().cpu().numpy())

        # Recover metadata in exactly the same order as the batch.
        #
        # We need to find the corresponding records from the sorted batch.
        #
        # Since the batch was created from `records`, simply use those
        # records directly.
        batch_start = len(output_doc_ids)
        batch_records = batches[len(vector_chunks) - 1]

        output_doc_ids.extend(r["doc_id"] for r in batch_records)

        output_chunk_ids.extend(r["chunk_id"] for r in batch_records)

        output_starts.extend(starts)
        output_ends.extend(ends)

    thread.join()

    if tokenize_error:
        raise tokenize_error[0]

    vectors_sorted = np.vstack(vector_chunks)

    # Restore original chunk order.
    inverse = np.empty(len(order), dtype=np.int64)

    for sorted_index, original_index in enumerate(order):
        inverse[sorted_index] = original_index

    vectors = np.empty_like(vectors_sorted)
    vectors[inverse] = vectors_sorted

    doc_ids_sorted = output_doc_ids
    chunk_ids_sorted = output_chunk_ids
    starts_sorted = np.asarray(output_starts, dtype=np.int64)
    ends_sorted = np.asarray(output_ends, dtype=np.int64)

    doc_ids = [None] * len(doc_ids_sorted)
    chunk_ids = [None] * len(chunk_ids_sorted)

    starts = np.empty_like(starts_sorted)
    ends = np.empty_like(ends_sorted)

    for sorted_index, original_index in enumerate(order):
        doc_ids[original_index] = doc_ids_sorted[sorted_index]
        chunk_ids[original_index] = chunk_ids_sorted[sorted_index]
        starts[original_index] = starts_sorted[sorted_index]
        ends[original_index] = ends_sorted[sorted_index]

    return {
        "vectors": vectors.astype(np.float32),
        "doc_ids": doc_ids,
        "chunk_ids": chunk_ids,
        "token_starts": starts,
        "token_ends": ends,
    }


# ---------------------------------------------------------------------------
# Partition processing
# ---------------------------------------------------------------------------

def process_partition(
    partition_path: str,
    input_dir: str,
    existing_stageA_dir: str,
    recovery_output_dir: str,
    overlap: int,
) -> dict[str, Any]:

    partition_path = Path(partition_path)
    input_dir = Path(input_dir)
    existing_stageA_dir = Path(existing_stageA_dir)
    recovery_output_dir = Path(recovery_output_dir)

    part_key = str(partition_path.resolve().relative_to(input_dir.resolve()))

    part_stem = (part_key.replace(os.sep, "__").rsplit(".", 1)[0])

    existing_dir = existing_stageA_dir / part_stem
    existing_npz = existing_dir / "embeddings.npz"

    if not existing_npz.exists():
        return {
            "partition": part_key,
            "status": "missing_original_embeddings",
            "documents": 0,
            "recovery_chunks": 0,
        }

    recovery_dir = recovery_output_dir / part_stem
    recovery_npz = recovery_dir / "recovery_embeddings.npz"
    recovery_manifest = (recovery_dir / "manifest_stageA_recovery.json")

    # Safe restart:
    # if recovery output already exists, don't recompute it.
    if recovery_npz.exists() and recovery_manifest.exists():
        return {
            "partition": part_key,
            "status": "already_done",
            "documents": 0,
            "recovery_chunks": 0,
        }

    df = pd.read_parquet(partition_path)

    texts = df["text"].tolist()

    if "doc_id" in df.columns:
        doc_ids = df["doc_id"].astype(str).tolist()
    else:
        doc_ids = [
            f"{partition_path.stem}_{i}"
            for i in range(len(texts))
        ]

    # Read the existing Stage-A result.
    existing = np.load(existing_npz, allow_pickle=True)

    existing_doc_ids = [str(x) for x in existing["doc_ids"]]

    if existing_doc_ids != doc_ids:
        raise RuntimeError(
            f"doc_id mismatch in {part_key}.\n"
            f"Existing embeddings: {len(existing_doc_ids)} docs\n"
            f"Input parquet:       {len(doc_ids)} docs"
        )

    del existing

    all_chunks: list[dict[str, Any]] = []

    documents_needing_recovery = 0

    for doc_id, text in zip(doc_ids, texts):

        chunks = make_recovery_chunks(text, overlap=overlap)

        if not chunks:
            continue

        documents_needing_recovery += 1

        for chunk_index, (input_ids, token_start, token_end) in enumerate(chunks, start=1):

            all_chunks.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_index,
                    "input_ids": input_ids,
                    "token_start": token_start,
                    "token_end": token_end,
                }
            )

    if not all_chunks:

        recovery_dir.mkdir(parents=True, exist_ok=True)

        np.savez(
            recovery_npz,
            vectors=np.empty(
                (
                    0,
                    WORKER_MODEL.get_embedding_dimension(),
                ),
                dtype=np.float32,
            ),
            doc_ids=np.asarray([], dtype=object),
            chunk_ids=np.empty(0, dtype=np.int32),
            token_starts=np.empty(0, dtype=np.int64),
            token_ends=np.empty(0, dtype=np.int64),
        )

        manifest = {
            "partition": part_key,
            "documents": len(doc_ids),
            "documents_needing_recovery": 0,
            "recovery_chunks": 0,
            "embedding_dim": WORKER_MODEL.get_embedding_dimension(),
            "max_seq_length": WORKER_MODEL.max_seq_length,
            "overlap": overlap,
            "status": "complete",
            "created_at": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(),
            ),
        }

        recovery_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        return {
            "partition": part_key,
            "status": "complete",
            "documents": len(doc_ids),
            "documents_needing_recovery": 0,
            "recovery_chunks": 0,
        }

    print(
        f"[recovery] embedding {part_key}: "
        f"documents={len(doc_ids)} "
        f"documents_needing_recovery={documents_needing_recovery} "
        f"chunks={len(all_chunks)}",
        flush=True,
    )

    result = embed_recovery_chunks(all_chunks)

    recovery_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        recovery_npz,
        vectors=result["vectors"],
        doc_ids=np.asarray(
            result["doc_ids"],
            dtype=object,
        ),
        chunk_ids=np.asarray(
            result["chunk_ids"],
            dtype=np.int32,
        ),
        token_starts=result["token_starts"],
        token_ends=result["token_ends"],
    )

    manifest = {
        "partition": part_key,
        "documents": len(doc_ids),
        "documents_needing_recovery": documents_needing_recovery,
        "recovery_chunks": len(result["doc_ids"]),
        "embedding_dim": int(
            result["vectors"].shape[1]
        ),
        "max_seq_length": int(
            WORKER_MODEL.max_seq_length
        ),
        "overlap": overlap,
        "status": "complete",
        "created_at": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(),
        ),
    }

    recovery_manifest.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "partition": part_key,
        "status": "complete",
        "documents": len(doc_ids),
        "documents_needing_recovery": documents_needing_recovery,
        "recovery_chunks": len(result["doc_ids"]),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Stage A recovery: embed only document tails that were "
            "truncated by the original Stage-A pass."
        )
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        help="Original parquet input directory.",
    )

    parser.add_argument(
        "--existing-stageA-dir",
        required=True,
        help=(
            "Existing Stage-A output directory containing "
            "<partition>/embeddings.npz."
        ),
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Separate directory for recovery embeddings.",
    )

    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=(
            "Number of content tokens overlapping between recovery "
            "windows. Default: 64."
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--device",
        action="append",
        required=True,
        help=(
            "GPU device(s), e.g. --device 0 --device 1 "
            "or --device 0,1,2,3."
        ),
    )

    parser.add_argument(
        "--torch-dtype",
        choices=[
            "float32",
            "float16",
            "bfloat16",
        ],
        default="bfloat16",
    )

    parser.add_argument(
        "--tokenizer-threads-per-worker",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--multiprocessing-start-method",
        default=DEFAULT_MULTIPROCESSING_START_METHOD,
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    existing_stageA_dir = Path(args.existing_stageA_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------
    # Discover partitions
    # ---------------------------------------------------------------

    partitions = sorted(str(p) for p in input_dir.rglob("*.parquet"))

    if not partitions:
        raise RuntimeError(f"No parquet files found in {input_dir}")

    print(f"[recovery] found {len(partitions)} partitions", flush=True)

    # ---------------------------------------------------------------
    # Devices
    # ---------------------------------------------------------------

    devices = []

    for raw in args.device:
        for item in raw.split(","):
            item = item.strip()

            if item:
                devices.append(
                    f"cuda:{item}"
                    if item.isdigit()
                    else item
                )

    if not devices:
        raise RuntimeError("No GPUs specified.")

    num_gpus = len(devices)

    # ---------------------------------------------------------------
    # Tokenizer threads
    # ---------------------------------------------------------------

    if args.tokenizer_threads_per_worker > 0:
        tokenizer_threads = (args.tokenizer_threads_per_worker)
    else:

        try:
            available_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            available_cpus = (os.cpu_count() or num_gpus)

        tokenizer_threads = max(1, (available_cpus - 2) // max(1, num_gpus))

    print(
        f"[recovery] GPUs={devices} "
        f"batch_size={args.batch_size} "
        f"overlap={args.overlap} "
        f"tokenizer_threads={tokenizer_threads}",
        flush=True,
    )

    # ---------------------------------------------------------------
    # GPU workers
    # ---------------------------------------------------------------

    mp_context = mp.get_context(args.multiprocessing_start_method)

    device_queue = mp_context.Queue()

    for device in devices:
        device_queue.put(device)

    executor = ProcessPoolExecutor(
        max_workers=num_gpus,
        initializer=init_embedding_worker,
        initargs=(
            args.embedding_model,
            args.batch_size,
            device_queue,
            args.torch_dtype,
            tokenizer_threads,
        ),
        mp_context=mp_context,
    )

    try:

        futures = [
            executor.submit(
                process_partition,
                partition,
                str(input_dir),
                str(existing_stageA_dir),
                str(output_dir),
                args.overlap,
            )
            for partition in partitions
        ]

        completed = 0

        for future in futures:

            result = future.result()

            completed += 1

            print(
                f"[recovery] "
                f"{completed}/{len(futures)} "
                f"{result}",
                flush=True,
            )

    finally:
        executor.shutdown(wait=True, cancel_futures=True)

if __name__ == "__main__":
    main()