#!/usr/bin/env python
"""
Stage A recovery - GPU embedding stage.

Paired with 04aa_tokenize_rest.py (the CPU-only stage). This script does
exactly one thing on the GPU allocation: read pre-tokenized recovery
chunks and run the model's forward pass on them, in large batches. It
never touches raw document text and never runs the tokenizer's WordPiece
encoder - the only per-batch CPU work left is `tokenizer.pad()`, which is
list/tensor bookkeeping on already-tokenized ids, not text tokenization,
so it no longer competes with the GPU workers for cores the way the
combined script's tokenizer threads did.

Read/embed/write are overlapped across partitions using the same
reader-pool / GPU-worker-pool / writer-pool + event-queue pattern as
04a_compute_embeddings.py, so while one partition's chunks are being
embedded, the next partition's chunks are already being read from disk,
and a finished partition's output is written concurrently with the next
partition's embedding.

Reads, per partition, from <tokenized-dir>/<partition-stem>/:
    chunks.npz
    manifest_tokenize.json

Writes, per partition, to <output-dir>/<partition-stem>/:
    recovery_embeddings.npz  (vectors, doc_ids, chunk_ids, token_starts,
                               token_ends, char_starts, char_ends)
    manifest_stageA_recovery.json

(Same output contract as the original combined 04aa_compute_rest.py, plus
char_starts/char_ends carried through from the tokenize stage so a
recovery-chunk hit can be sliced directly out of the original document
text at query time.)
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
from semantic_index_common import assign_partitions
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_BATCH_SIZE = 4096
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
) -> None:
    """
    Runs once per GPU worker process. Unlike the combined script's worker,
    this one never tokenizes raw text, so there is no tokenizer-thread
    sizing to worry about here - `tokenizer.pad()` on already-tokenized
    ids is cheap enough to run on a single thread without becoming a
    bottleneck.
    """

    global WORKER_MODEL, WORKER_BATCH_SIZE, WORKER_DEVICE

    WORKER_BATCH_SIZE = batch_size
    WORKER_DEVICE = device_queue.get()

    import torch
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"device": WORKER_DEVICE}
    if torch_dtype != "float32":
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[torch_dtype]
        model_kwargs["model_kwargs"] = {"torch_dtype": dtype}

    WORKER_MODEL = SentenceTransformer(embedding_model_path, **model_kwargs)

    print(
        f"[embed-worker] pid={os.getpid()} device={WORKER_DEVICE} "
        f"dtype={next(WORKER_MODEL.parameters()).dtype}",
        flush=True,
    )


def embed_chunk_shard(chunk_data: dict[str, Any]) -> dict[str, Any]:
    """
    Embed a shard of pre-tokenized recovery chunks.

    Takes a *columnar* representation (a handful of contiguous numpy
    arrays: one flat int32 buffer of all input_ids back-to-back, plus an
    `offsets` array marking each chunk's slice into it) rather than a
    Python list of per-chunk dicts. Two reasons, both visible in the
    per-partition timing logs before this change:

      1. Pickling this dict to send across the ProcessPoolExecutor
         boundary is a handful of large array copies, not tens of
         thousands of small per-object pickle operations - the latter
         was showing up as "queue_wait_s" in the logs (that number
         conflates real GPU-queue waiting with IPC/pickling time, since
         it's measured from submit() to the worker actually starting).
      2. Padding is now a couple of numpy fills (`np.full` + slice
         assignment) instead of `tokenizer.pad()`, which - despite doing
         no text tokenization - is pure-Python bookkeeping with no
         Rust/C acceleration behind it. That's why pad_s was showing up
         *larger* than the actual GPU forward pass in the logs; that was
         never supposed to happen.

    Returns vectors plus per-chunk metadata, the device this ran on, and
    the same pad_s/forward_s diagnostic split as before.
    """

    import torch

    t_start = time.time()

    n = len(chunk_data["doc_ids"])

    if n == 0:
        return {
            "vectors": np.empty((0, WORKER_MODEL.get_embedding_dimension()), dtype=np.float32),
            "doc_ids": [],
            "chunk_ids": np.empty(0, dtype=np.int32),
            "token_starts": np.empty(0, dtype=np.int64),
            "token_ends": np.empty(0, dtype=np.int64),
            "char_starts": np.empty(0, dtype=np.int64),
            "char_ends": np.empty(0, dtype=np.int64),
            "device": str(WORKER_DEVICE),
            "pad_s": 0.0,
            "forward_s": 0.0,
            "compute_s": time.time() - t_start,
        }

    tokenizer = WORKER_MODEL.tokenizer
    device = WORKER_MODEL.device
    pad_id = tokenizer.pad_token_id

    if pad_id is None:
        raise RuntimeError("Tokenizer has no pad_token_id; cannot pad batches.")

    if getattr(tokenizer, "padding_side", "right") != "right":
        raise RuntimeError(
            f"Tokenizer padding_side={tokenizer.padding_side!r}, but this "
            "fast-path padding routine assumes right-padding (true for "
            "BERT-style encoder models like bge-small). Revisit before "
            "swapping in a left-padding tokenizer."
        )

    offsets = chunk_data["offsets"]
    input_ids_flat = chunk_data["input_ids_flat"]
    lengths = np.diff(offsets)

    # Ascending length order minimizes padding waste within each
    # fixed-size batch - same rationale as before, just computed with
    # argsort over a numpy array instead of sorted() over Python dicts.
    order = np.argsort(lengths, kind="stable")

    vector_chunks = []
    pad_s = 0.0
    forward_s = 0.0

    for start in range(0, n, WORKER_BATCH_SIZE):
        batch_order = order[start:start + WORKER_BATCH_SIZE]

        t0 = time.time()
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
            "input_ids": torch.from_numpy(input_ids_arr),
            "attention_mask": torch.from_numpy(attention_mask_arr),
        }
        pad_s += time.time() - t0

        t0 = time.time()
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.no_grad():
            output = WORKER_MODEL.forward(batch)

        vectors = torch.nn.functional.normalize(output["sentence_embedding"], p=2, dim=1)
        vector_chunks.append(vectors.float().cpu().numpy())
        forward_s += time.time() - t0

    vectors_sorted = np.vstack(vector_chunks)

    # Undo the length-sort - only the vectors were ever reordered; every
    # other field (doc_ids, chunk_ids, token_starts/ends, char_starts/ends)
    # stayed in original chunks.npz order the whole time and needs no
    # per-element Python loop to restore.
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)
    vectors = vectors_sorted[inverse]

    return {
        "vectors": vectors.astype(np.float32),
        "doc_ids": chunk_data["doc_ids"],
        "chunk_ids": chunk_data["chunk_ids"],
        "token_starts": chunk_data["token_starts"],
        "token_ends": chunk_data["token_ends"],
        "char_starts": chunk_data["char_starts"],
        "char_ends": chunk_data["char_ends"],
        "device": str(WORKER_DEVICE),
        "pad_s": pad_s,
        "forward_s": forward_s,
        "compute_s": time.time() - t_start,
    }


# ---------------------------------------------------------------------------
# Reader / writer (CPU-light, run in thread pools on the GPU job's own
# reserved cores - just numpy/json I/O, no tokenization)
# ---------------------------------------------------------------------------

def read_tokenized_partition(chunks_npz_path: str, tokenized_dir: str) -> dict[str, Any]:
    chunks_npz_path = Path(chunks_npz_path)
    part_dir = chunks_npz_path.parent
    part_stem = str(part_dir.relative_to(Path(tokenized_dir)))

    manifest = json.loads(
        (part_dir / "manifest_tokenize.json").read_text(encoding="utf-8")
    )

    # Columnar load: keep everything as contiguous numpy arrays. input_ids
    # is stored as a dtype=object array of variable-length int32 arrays in
    # chunks.npz - flatten it into one contiguous buffer + an offsets
    # array (offsets[i]:offsets[i+1] is chunk i's slice) instead of a
    # Python list of per-chunk dicts. This is what gets pickled across
    # the ProcessPoolExecutor boundary to the GPU worker, and a handful of
    # big contiguous arrays pickles far faster than tens of thousands of
    # small per-chunk objects would.
    with np.load(chunks_npz_path, allow_pickle=True) as data:
        doc_ids = data["doc_ids"]
        chunk_ids = data["chunk_ids"]
        token_starts = data["token_starts"]
        token_ends = data["token_ends"]
        char_starts = data["char_starts"]
        char_ends = data["char_ends"]
        input_ids_ragged = data["input_ids"]

        lengths = np.fromiter(
            (len(x) for x in input_ids_ragged), dtype=np.int64, count=len(input_ids_ragged)
        )
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])

        if len(input_ids_ragged):
            input_ids_flat = np.concatenate(input_ids_ragged).astype(np.int32, copy=False)
        else:
            input_ids_flat = np.empty(0, dtype=np.int32)

    chunk_data = {
        "doc_ids": doc_ids,
        "chunk_ids": chunk_ids,
        "token_starts": token_starts,
        "token_ends": token_ends,
        "char_starts": char_starts,
        "char_ends": char_ends,
        "input_ids_flat": input_ids_flat,
        "offsets": offsets,
    }

    return {
        "part_key": manifest["partition"],
        "part_stem": part_stem,
        "chunk_data": chunk_data,
        "manifest": manifest,
    }


def write_recovery_embeddings(
    result: dict[str, Any],
    manifest_in: dict[str, Any],
    part_key: str,
    part_stem: str,
    output_dir: str,
) -> str:
    part_dir = Path(output_dir) / part_stem
    part_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        part_dir / "recovery_embeddings.npz",
        vectors=result["vectors"],
        doc_ids=np.asarray(result["doc_ids"], dtype=object),
        chunk_ids=np.asarray(result["chunk_ids"], dtype=np.int32),
        token_starts=result["token_starts"],
        token_ends=result["token_ends"],
        char_starts=result["char_starts"],
        char_ends=result["char_ends"],
    )

    manifest = {
        "partition": part_key,
        "documents": manifest_in["documents"],
        "documents_needing_recovery": manifest_in["documents_needing_recovery"],
        "recovery_chunks": len(result["doc_ids"]),
        "embedding_dim": int(result["vectors"].shape[1]) if len(result["vectors"]) else 0,
        "max_seq_length": manifest_in["max_seq_length"],
        "overlap": manifest_in["overlap"],
        "status": "complete",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    (part_dir / "manifest_stageA_recovery.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    return part_key


# ---------------------------------------------------------------------------
# Main - reader pool / GPU pool / writer pool with event-queue overlap,
# mirroring 04a_compute_embeddings.py
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage A recovery - GPU stage: embed pre-tokenized recovery chunks."
    )

    parser.add_argument("--tokenized-dir", required=True, help="Output directory of 04aa_tokenize_rest.py.")
    parser.add_argument("--output-dir", required=True, help="Final directory for recovery embeddings.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--torch-dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--reader-workers", type=int, default=2)
    parser.add_argument("--writer-workers", type=int, default=2)
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=None,
        help="Max partitions open between read and write at once. Defaults to 2x GPU count.",
    )
    parser.add_argument("--multiprocessing-start-method", default=DEFAULT_MULTIPROCESSING_START_METHOD)

    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--num-nodes", type=int, default=1)

    args = parser.parse_args()

    if not 0 <= args.node_id < args.num_nodes:
        raise ValueError(
            f"--node-id ({args.node_id}) must be in [0, {args.num_nodes})"
        )

    tokenized_dir = Path(args.tokenized_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_chunk_files = sorted(
        str(p) for p in tokenized_dir.rglob("chunks.npz")
    )

    if not all_chunk_files:
        raise RuntimeError(
            f"No chunks.npz files found under {tokenized_dir} "
            f"- run 04aa_tokenize_rest.py first."
        )

    chunk_partitions = assign_partitions(
        all_chunk_files,
        args.node_id,
        args.num_nodes,
    )

    def part_stem_of(chunks_path: str) -> str:
        return str(Path(chunks_path).parent.relative_to(tokenized_dir))

    pending = [
        p for p in chunk_partitions
        if not (
            output_dir
            / part_stem_of(p)
            / "manifest_stageA_recovery.json"
        ).exists()
    ]

    print(
        f"[embed] node={args.node_id}/{args.num_nodes} "
        f"found_total={len(all_chunk_files)} "
        f"assigned={len(chunk_partitions)} "
        f"pending={len(pending)} "
        f"already_done={len(chunk_partitions) - len(pending)}",
        flush=True,
    )

    if not pending:
        print("[embed] Nothing to do.", flush=True)
        return

    devices = []
    for raw in args.device:
        for item in raw.split(","):
            item = item.strip()
            if item:
                devices.append(f"cuda:{item}" if item.isdigit() else item)

    num_gpus = len(devices)

    if args.max_inflight is None:
        args.max_inflight = max(1, num_gpus * 2)

    mp_context = mp.get_context(args.multiprocessing_start_method)
    device_queue = mp_context.Queue()
    for device in devices:
        device_queue.put(device)

    gpu_executor = ProcessPoolExecutor(
        max_workers=num_gpus,
        initializer=init_embedding_worker,
        initargs=(args.embedding_model, args.batch_size, device_queue, args.torch_dtype),
        mp_context=mp_context,
    )

    reader_pool = ThreadPoolExecutor(max_workers=args.reader_workers)
    writer_pool = ThreadPoolExecutor(max_workers=args.writer_workers)

    print(
        f"[embed] gpus={num_gpus} max_inflight={args.max_inflight} "
        f"batch_size={args.batch_size} dtype={args.torch_dtype}",
        flush=True,
    )

    event_queue: queue.Queue = queue.Queue()
    outstanding = 0
    pending_index = 0
    completed_count = 0

    accumulators: dict[str, dict[str, Any]] = {}
    timings: dict[str, dict[str, float]] = {}

    def track(future, kind, context) -> None:
        nonlocal outstanding
        outstanding += 1
        future.add_done_callback(functools.partial(on_done, kind=kind, context=context))

    def on_done(future, kind, context) -> None:
        event_queue.put((kind, context, future))

    def admit_read() -> None:
        nonlocal pending_index
        if pending_index >= len(pending):
            return
        path = pending[pending_index]
        pending_index += 1
        future = reader_pool.submit(read_tokenized_partition, path, str(tokenized_dir))
        timings[path] = {"read_submit": time.time()}
        track(future, "read", (path,))

    for _ in range(min(args.max_inflight, len(pending))):
        admit_read()

    try:
        while outstanding:
            kind, context, future = event_queue.get()
            outstanding -= 1

            if kind == "read":
                (path,) = context
                try:
                    data = future.result()
                except Exception as exc:
                    print(
                        f"[embed] skipping unreadable partition: {path} "
                        f"({type(exc).__name__}: {exc})",
                        flush=True,
                    )

                    # This partition is lost from this run, but the pipeline
                    # continues immediately with the next pending partition.
                    admit_read()
                    continue

                part_key = data["part_key"]
                part_stem = data["part_stem"]
                chunk_data = data["chunk_data"]
                chunk_count = len(chunk_data["doc_ids"])

                t = timings.pop(path, {"read_submit": time.time()})
                t["read_done"] = time.time()
                t["embed_submit"] = t["read_done"]
                t["chunk_count"] = chunk_count
                timings[part_key] = t

                accumulators[part_key] = {
                    "part_stem": part_stem,
                    "manifest_in": data["manifest"],
                }

                print(f"[embed] embedding {part_key}: chunks={chunk_count}", flush=True)

                future = gpu_executor.submit(embed_chunk_shard, chunk_data)
                track(future, "embed", (part_key,))

            elif kind == "embed":
                (part_key,) = context
                result = future.result()

                acc = accumulators[part_key]

                future = writer_pool.submit(
                    write_recovery_embeddings,
                    result,
                    acc["manifest_in"],
                    part_key,
                    acc["part_stem"],
                    str(output_dir),
                )
                t = timings[part_key]
                t["embed_done"] = time.time()
                t["write_submit"] = t["embed_done"]
                t["compute_s"] = result["compute_s"]
                t["pad_s"] = result["pad_s"]
                t["forward_s"] = result["forward_s"]
                t["device"] = result["device"]
                track(future, "write", (part_key,))

                del accumulators[part_key]

            elif kind == "write":
                (part_key,) = context
                completed_key = future.result()
                completed_count += 1

                t = timings.pop(part_key, {})
                now = time.time()
                read_s = t.get("read_done", now) - t.get("read_submit", now)
                embed_s = t.get("embed_done", now) - t.get("embed_submit", now)
                compute_s = t.get("compute_s", 0.0)
                pad_s = t.get("pad_s", 0.0)
                forward_s = t.get("forward_s", 0.0)
                device = t.get("device", "unknown")
                queue_wait_s = max(0.0, embed_s - compute_s)
                write_s = now - t.get("write_submit", now)
                total_s = now - t.get("read_submit", now)
                chunks = t.get("chunk_count", 0)

                print(
                    f"[embed] wrote {completed_key} ({completed_count}/{len(pending)}) "
                    f"chunks={chunks} gpu={device} read_s={read_s:.2f} embed_s={embed_s:.2f} "
                    f"(compute_s={compute_s:.2f} [pad_s={pad_s:.2f} fwd_s={forward_s:.2f}] "
                    f"queue_wait_s={queue_wait_s:.2f}) write_s={write_s:.2f} total_s={total_s:.2f}",
                    flush=True,
                )

                admit_read()

    finally:
        reader_pool.shutdown(wait=True, cancel_futures=True)
        gpu_executor.shutdown(wait=True, cancel_futures=True)
        writer_pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()