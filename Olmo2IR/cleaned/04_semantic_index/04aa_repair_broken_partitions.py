#!/usr/bin/env python
"""
Scan pre-tokenized partitions for corruption (bad magic numbers, truncated zip,
JSON errors) and re-tokenize + embed faulty ones in a single sweep on GPU.
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import os
import queue
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from semantic_index_common import assign_partitions

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_BATCH_SIZE = 4096
DEFAULT_OVERLAP = 64
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"

WORKER_MODEL = None
WORKER_BATCH_SIZE = DEFAULT_BATCH_SIZE
WORKER_DEVICE = None
WORKER_OVERLAP = DEFAULT_OVERLAP


# ---------------------------------------------------------------------------
# Integrity Verification (Fast Scan)
# ---------------------------------------------------------------------------

def is_partition_valid(chunks_npz_path: Path) -> bool:
    """Fast integrity check for chunks.npz and manifest_tokenize.json."""
    manifest_path = chunks_npz_path.parent / "manifest_tokenize.json"
    if not manifest_path.exists():
        return False

    try:
        # Check manifest JSON
        with open(manifest_path, "r", encoding="utf-8") as f:
            json.load(f)

        # Check NPZ headers & keys (np.load with lazy access catches bad magic numbers)
        with np.load(chunks_npz_path, allow_pickle=True) as data:
            _ = data["doc_ids"]
            _ = data["chunk_ids"]
            _ = data["token_starts"]
            _ = data["token_ends"]
            _ = data["char_starts"]
            _ = data["char_ends"]
            _ = data["input_ids"]
        return True
    except (json.JSONDecodeError, ValueError, OSError, KeyError, Exception):
        return False


# ---------------------------------------------------------------------------
# GPU Worker Setup & Single-Sweep Pipeline
# ---------------------------------------------------------------------------

def init_gpu_worker(
    embedding_model_path: str,
    batch_size: int,
    overlap: int,
    device_queue: Any,
    torch_dtype: str,
) -> None:
    global WORKER_MODEL, WORKER_BATCH_SIZE, WORKER_DEVICE, WORKER_OVERLAP

    WORKER_BATCH_SIZE = batch_size
    WORKER_OVERLAP = overlap
    WORKER_DEVICE = device_queue.get()

    import torch
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"device": WORKER_DEVICE}
    if torch_dtype != "float32":
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[torch_dtype]
        model_kwargs["model_kwargs"] = {"torch_dtype": dtype}

    WORKER_MODEL = SentenceTransformer(embedding_model_path, **model_kwargs)
    print(
        f"[repair-worker] pid={os.getpid()} device={WORKER_DEVICE} "
        f"dtype={next(WORKER_MODEL.parameters()).dtype}",
        flush=True,
    )


def add_special_tokens(tokenizer, content_ids: list[int]) -> dict[str, list[int]]:
    if hasattr(tokenizer, "prepare_for_model"):
        prepared = tokenizer.prepare_for_model(
            content_ids, add_special_tokens=True, truncation=False, return_attention_mask=True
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
        raise RuntimeError("Tokenizer does not support standard special tokens.")
    return {"input_ids": input_ids}


def make_recovery_chunks(tokenizer, max_seq_length: int, text: str, overlap: int):
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_window = max_seq_length - special_tokens

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )
    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    n_tokens = len(token_ids)

    if n_tokens <= content_window:
        return []

    stride = content_window - overlap
    chunks = []
    start = content_window - overlap

    while start < n_tokens:
        end = min(start + content_window, n_tokens)
        content_ids = token_ids[start:end]
        content_offsets = offsets[start:end]
        char_start = content_offsets[0][0]
        char_end = content_offsets[-1][1]

        prepared = add_special_tokens(tokenizer, content_ids)
        chunks.append((prepared["input_ids"], start, end, char_start, char_end))
        if end >= n_tokens:
            break
        start += stride

    return chunks


def process_broken_partition_sweep(task_info: dict[str, Any]) -> dict[str, Any]:
    """Tokenizes raw Parquet text and embeds it in a single GPU pass."""
    import torch

    t_start = time.time()
    partition_path = Path(task_info["parquet_path"])

    df = pd.read_parquet(partition_path)
    texts = df["text"].tolist()
    doc_ids = df["doc_id"].astype(str).tolist() if "doc_id" in df.columns else [f"{partition_path.stem}_{i}" for i in range(len(texts))]

    tokenizer = WORKER_MODEL.tokenizer
    max_seq_length = WORKER_MODEL.max_seq_length or 512

    all_input_ids = []
    all_doc_ids = []
    all_chunk_ids = []
    all_starts = []
    all_ends = []
    all_char_starts = []
    all_char_ends = []
    docs_needing_recovery = 0

    # Tokenization Phase
    for doc_id, text in zip(doc_ids, texts):
        chunks = make_recovery_chunks(tokenizer, max_seq_length, text, WORKER_OVERLAP)
        if not chunks:
            continue
        docs_needing_recovery += 1
        for c_idx, (input_ids, chunk_tok_start, chunk_tok_end, c_start, c_end) in enumerate(chunks, start=1):
            all_input_ids.append(np.asarray(input_ids, dtype=np.int32))
            all_doc_ids.append(doc_id)
            all_chunk_ids.append(c_idx)
            all_starts.append(chunk_tok_start)
            all_ends.append(chunk_tok_end)
            all_char_starts.append(c_start)
            all_char_ends.append(c_end)

    n = len(all_doc_ids)

    if n == 0:
        return {
            "vectors": np.empty((0, WORKER_MODEL.get_embedding_dimension()), dtype=np.float32),
            "doc_ids": [],
            "chunk_ids": np.empty(0, dtype=np.int32),
            "token_starts": np.empty(0, dtype=np.int64),
            "token_ends": np.empty(0, dtype=np.int64),
            "char_starts": np.empty(0, dtype=np.int64),
            "char_ends": np.empty(0, dtype=np.int64),
            "part_key": task_info["part_key"],
            "part_stem": task_info["part_stem"],
            "docs_total": len(doc_ids),
            "docs_recovery": 0,
            "max_seq_length": max_seq_length,
            "compute_s": time.time() - t_start,
        }

    # Columnar prep for GPU batching
    lengths = np.fromiter((len(x) for x in all_input_ids), dtype=np.int64, count=n)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    input_ids_flat = np.concatenate(all_input_ids).astype(np.int32, copy=False)

    pad_id = tokenizer.pad_token_id
    order = np.argsort(lengths, kind="stable")
    device = WORKER_MODEL.device

    vector_chunks = []
    for start in range(0, n, WORKER_BATCH_SIZE):
        batch_order = order[start : start + WORKER_BATCH_SIZE]
        batch_lengths = lengths[batch_order]
        max_len = int(batch_lengths.max())
        bsz = len(batch_order)

        input_ids_arr = np.full((bsz, max_len), pad_id, dtype=np.int64)
        attention_mask_arr = np.zeros((bsz, max_len), dtype=np.int64)

        for row, idx in enumerate(batch_order):
            s, e = offsets[idx], offsets[idx + 1]
            length = e - s
            input_ids_arr[row, :length] = input_ids_flat[s:e]
            attention_mask_arr[row, :length] = 1

        batch = {
            "input_ids": torch.from_numpy(input_ids_arr).to(device),
            "attention_mask": torch.from_numpy(attention_mask_arr).to(device),
        }

        with torch.no_grad():
            output = WORKER_MODEL.forward(batch)

        vectors = torch.nn.functional.normalize(output["sentence_embedding"], p=2, dim=1)
        vector_chunks.append(vectors.float().cpu().numpy())

    vectors_sorted = np.vstack(vector_chunks)
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)
    vectors = vectors_sorted[inverse]

    return {
        "vectors": vectors.astype(np.float32),
        "doc_ids": all_doc_ids,
        "chunk_ids": np.asarray(all_chunk_ids, dtype=np.int32),
        "token_starts": np.asarray(all_starts, dtype=np.int64),
        "token_ends": np.asarray(all_ends, dtype=np.int64),
        "char_starts": np.asarray(all_char_starts, dtype=np.int64),
        "char_ends": np.asarray(all_char_ends, dtype=np.int64),
        "part_key": task_info["part_key"],
        "part_stem": task_info["part_stem"],
        "docs_total": len(doc_ids),
        "docs_recovery": docs_needing_recovery,
        "max_seq_length": max_seq_length,
        "compute_s": time.time() - t_start,
    }


def write_recovery_embeddings(result: dict[str, Any], output_dir: str) -> str:
    part_dir = Path(output_dir) / result["part_stem"]
    part_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        part_dir / "recovery_embeddings.npz",
        vectors=result["vectors"],
        doc_ids=np.asarray(result["doc_ids"], dtype=object),
        chunk_ids=result["chunk_ids"],
        token_starts=result["token_starts"],
        token_ends=result["token_ends"],
        char_starts=result["char_starts"],
        char_ends=result["char_ends"],
    )

    manifest = {
        "partition": result["part_key"],
        "documents": result["docs_total"],
        "documents_needing_recovery": result["docs_recovery"],
        "recovery_chunks": len(result["doc_ids"]),
        "embedding_dim": int(result["vectors"].shape[1]) if len(result["vectors"]) else 0,
        "max_seq_length": result["max_seq_length"],
        "status": "repaired_and_completed",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    (part_dir / "manifest_stageA_recovery.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    return result["part_key"]


# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Repair corrupt pre-tokenized partitions on GPU.")
    parser.add_argument("--tokenized-dir", required=True)
    parser.add_argument("--input-dir", required=True, help="Raw Parquet directory")
    parser.add_argument("--output-dir", required=True, help="Final recovery embeddings directory")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--torch-dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--multiprocessing-start-method", default=DEFAULT_MULTIPROCESSING_START_METHOD)
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated list of specific partitions to repair, by their relative parquet "
        "path (the same string printed as part_key in the embed/tokenize logs, e.g. "
        "'worker_node028_w25/partition_00059.parquet'). Skips the full-corpus corruption scan "
        "entirely and repairs exactly these - use this when you already know which partitions "
        "are broken instead of re-scanning everything to rediscover them.",
    )

    args = parser.parse_args()

    tokenized_dir = Path(args.tokenized_dir).resolve()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.only:
        # Targeted mode: no scan at all. Build tasks directly from the
        # given relative parquet paths, using the same part_key -> part_stem
        # rule the tokenize/embed scripts use, so output lands in the exact
        # same partition directory a normal run would have used.
        broken_tasks = []
        for part_key in (p.strip() for p in args.only.split(",")):
            if not part_key:
                continue
            parquet_path = input_dir / part_key
            part_stem = part_key.replace(os.sep, "__").rsplit(".", 1)[0]
            if not parquet_path.exists():
                print(f"[warning] Source parquet not found for --only entry: {part_key} "
                      f"(looked at {parquet_path})", flush=True)
                continue
            broken_tasks.append({
                "parquet_path": str(parquet_path),
                "part_key": part_key,
                "part_stem": part_stem,
            })
        print(f"[repair] --only given: targeting {len(broken_tasks)} named partition(s), no scan.", flush=True)
    else:
        all_chunk_files = sorted(str(p) for p in tokenized_dir.rglob("chunks.npz"))
        assigned_chunks = assign_partitions(all_chunk_files, args.node_id, args.num_nodes)

        print(
            f"[scan] Node {args.node_id}/{args.num_nodes}: Scanning {len(assigned_chunks)} "
            f"partitions for corruption...",
            flush=True,
        )

        broken_tasks = []
        for chunk_path_str in assigned_chunks:
            chunk_path = Path(chunk_path_str)
            if not is_partition_valid(chunk_path):
                part_stem = str(chunk_path.parent.relative_to(tokenized_dir))
                parquet_name = part_stem.replace("__", os.sep) + ".parquet"
                parquet_path = input_dir / parquet_name

                if parquet_path.exists():
                    broken_tasks.append({
                        "chunks_path": str(chunk_path),
                        "parquet_path": str(parquet_path),
                        "part_key": parquet_name,
                        "part_stem": part_stem,
                    })
                else:
                    print(f"[warning] Source Parquet not found for broken partition: {parquet_name}", flush=True)

        print(f"[scan] Found {len(broken_tasks)} broken partitions needing full re-sweep.", flush=True)

    if not broken_tasks:
        print("[repair] No corrupt partitions found. Done.", flush=True)
        return

    devices = [f"cuda:{d}" if d.isdigit() else d for raw in args.device for d in raw.split(",") if d.strip()]
    num_gpus = len(devices)

    mp_context = mp.get_context(args.multiprocessing_start_method)
    device_queue = mp_context.Queue()
    for d in devices:
        device_queue.put(d)

    gpu_executor = ProcessPoolExecutor(
        max_workers=num_gpus,
        initializer=init_gpu_worker,
        initargs=(args.embedding_model, args.batch_size, args.overlap, device_queue, args.torch_dtype),
        mp_context=mp_context,
    )

    writer_pool = ThreadPoolExecutor(max_workers=2)

    try:
        futures = []
        for task in broken_tasks:
            print(f"[sweep] Submitting repair sweep for: {task['part_key']}", flush=True)
            f = gpu_executor.submit(process_broken_partition_sweep, task)
            futures.append(f)

        for future in futures:
            result = future.result()
            w_future = writer_pool.submit(write_recovery_embeddings, result, str(output_dir))
            completed_key = w_future.result()
            print(f"[repair] Successfully repaired and outputted: {completed_key} (compute_s={result['compute_s']:.2f})", flush=True)

    finally:
        gpu_executor.shutdown(wait=True, cancel_futures=True)
        writer_pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()