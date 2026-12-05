#!/usr/bin/env python

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_index_common import StageCheckpointManager, assign_partitions


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"
STAGE = "stageA_embed"

WORKER_MODEL = None
WORKER_BATCH_SIZE = 1024
WORKER_DEVICE = None


def init_embedding_worker(
    embedding_model_path: str,
    batch_size: int,
    device_queue: Any,
    torch_dtype: str,
    tokenizer_threads: int,
) -> None:
    """Runs once per GPU worker process. The worker owns tokenization *and*
    the forward pass for every shard it is handed (see embed_shard below) -
    there is no separate CPU-side tokenization stage feeding it over IPC.

    tokenizer_threads MUST be set explicitly and BEFORE the SentenceTransformer
    (and its tokenizer) is constructed: fast tokenizers size their internal
    Rayon thread pool from RAYON_NUM_THREADS if set, or num_cpus::get() if
    not - and on SLURM/cgroup-limited nodes that library default frequently
    reads the *physical host's* core count rather than the job's actual
    --cpus-per-task allocation. Left unset, every one of these worker
    processes ends up racing to spin up a thread pool sized for the whole
    node, and they all contend for the handful of cores SLURM actually gave
    the job - which starves tokenization (and, downstream, the GPU) instead
    of speeding it up.
    """

    global WORKER_MODEL, WORKER_BATCH_SIZE, WORKER_DEVICE

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(max(1, tokenizer_threads))

    WORKER_BATCH_SIZE = batch_size
    WORKER_DEVICE = device_queue.get()

    import torch

    model_kwargs = {"device": WORKER_DEVICE}
    if torch_dtype != "float32":
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[torch_dtype]
        model_kwargs["model_kwargs"] = {"torch_dtype": dtype}

    WORKER_MODEL = SentenceTransformer(embedding_model_path, **model_kwargs)

    actual_dtype = next(WORKER_MODEL.parameters()).dtype
    print(
        f"[stageA-worker] pid={os.getpid()} device={WORKER_DEVICE} "
        f"dtype={actual_dtype} tokenizer_threads={tokenizer_threads}",
        flush=True,
    )


def embed_shard(texts: list[str]) -> tuple[np.ndarray, str, float, float, float]:
    """Tokenize + forward a shard entirely inside the GPU worker process,
    with tokenization and the GPU forward pass running concurrently.

    Plain SentenceTransformer.encode() tokenizes a batch, then forwards it,
    then tokenizes the next batch - strictly sequential. The GPU sits idle
    for the entire CPU-tokenize portion of every batch, and since one
    worker process is pinned to one GPU and handles its shard serially,
    nothing else can use that GPU in the meantime either. That was
    measured as the dominant cost here (embed_s barely scaled with doc
    count - a strong signal of a large, roughly-fixed serialization cost
    rather than compute scaling with data size).

    Instead: sort texts by length (minimizes padding per batch, same as
    encode() does internally), then run a background thread that tokenizes
    batch i+1 while the main thread runs the GPU forward pass for batch i.
    A small bounded queue (maxsize=2) gives a couple of batches of
    lookahead without unboundedly buffering tokenized tensors in memory.

    Returns (vectors, device, tokenize_s, forward_s, compute_s):
    - device: which GPU this shard actually ran on (cuda:0, cuda:1, ...) -
      lets the caller check that work is landing on every worker/GPU
      roughly evenly, not piling up on one while others sit idle.
    - tokenize_s / forward_s: total time spent inside preprocess() calls vs.
      forward()+normalize()+cpu() calls respectively. Since these run
      concurrently (one thread ahead of the other), they can each be close
      to compute_s rather than summing to it - what matters is which one is
      closer to compute_s: that's the side setting the pace. If tokenize_s
      is close to compute_s and forward_s is much smaller, tokenization is
      still the bottleneck even with pipelining (the GPU finishes early and
      waits); if it's the other way around, the GPU forward pass itself is
      the limiter and no amount of extra tokenizer threads will help further.
    - compute_s: wall-clock time this call took, measured from when this
      function actually started running (i.e. after the worker picked the
      task up) - so the caller can separate real tokenize+forward time from
      time a task spent queued waiting for a free GPU worker."""

    if WORKER_MODEL is None:
        raise RuntimeError("Embedding worker was not initialized.")

    import torch

    t_start = time.time()

    n = len(texts)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    batches = [
        sorted_texts[start:start + WORKER_BATCH_SIZE]
        for start in range(0, n, WORKER_BATCH_SIZE)
    ]

    tokenized_queue: queue.Queue = queue.Queue(maxsize=2)
    tokenize_error: list[BaseException] = []
    tokenize_s = 0.0

    def tokenizer_thread() -> None:
        nonlocal tokenize_s
        try:
            for batch_texts in batches:
                t0 = time.time()
                features = WORKER_MODEL.preprocess(batch_texts)
                tokenize_s += time.time() - t0
                tokenized_queue.put(features)
        except BaseException as exc:  # surfaced on the main thread below
            tokenize_error.append(exc)
        finally:
            tokenized_queue.put(None)  # sentinel: no more batches

    thread = threading.Thread(target=tokenizer_thread, daemon=True)
    thread.start()

    device = WORKER_MODEL.device
    vector_chunks = []
    forward_s = 0.0

    while True:
        features = tokenized_queue.get()
        if features is None:
            break

        t0 = time.time()
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in features.items()
        }

        with torch.no_grad():
            output = WORKER_MODEL.forward(batch)

        vectors = torch.nn.functional.normalize(output["sentence_embedding"], p=2, dim=1)
        vector_chunks.append(vectors.float().cpu().numpy())
        forward_s += time.time() - t0

    thread.join()

    if tokenize_error:
        raise tokenize_error[0]

    embeddings_sorted = np.vstack(vector_chunks)
    embeddings = np.empty_like(embeddings_sorted)
    embeddings[order] = embeddings_sorted

    return (
        embeddings.astype(np.float32),
        str(WORKER_DEVICE),
        tokenize_s,
        forward_s,
        time.time() - t_start,
    )


def read_partition(path: str, input_dir: str) -> dict[str, Any]:
    p = Path(path)
    df = pd.read_parquet(p)

    texts = df["text"].tolist()
    if "doc_id" in df.columns:
        doc_ids = df["doc_id"].astype(str).tolist()
    else:
        doc_ids = [f"{p.stem}_{i}" for i in range(len(texts))]

    part_key = str(p.resolve().relative_to(Path(input_dir).resolve()))
    part_stem = part_key.replace(os.sep, "__").rsplit(".", 1)[0]

    return {
        "part_key": part_key,
        "part_stem": part_stem,
        "doc_count": len(texts),
        "texts": texts,
        "doc_ids": doc_ids,
    }


def write_embeddings(embeddings: np.ndarray, doc_ids: list[str], texts: list[str], part_key: str, part_stem: str, output_dir: str) -> str:
    """texts is accepted but intentionally NOT written here. Stage B
    (04b_build_codebooks.py) re-reads text from the original source
    parquet instead, via the exact relative path recorded in
    manifest_stageA.json below - it runs on Romeo (128 idle cores, no
    GPU-adjacent contention), where a second parquet read costs nothing
    worth worrying about. Writing a full compressed copy of every
    document's text here, on Alpha, was directly competing with the
    tokenizer threads for the same scarce cores - moving that read to the
    machine that has slack to spare is a straightforward win over either
    keeping the duplicate copy or merely making it cheaper to write."""
    part_dir = Path(output_dir) / part_stem
    part_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        part_dir / "embeddings.npz",
        vectors=embeddings,
        doc_ids=np.asarray(doc_ids, dtype=object),
    )

    manifest = {
        "partition": part_key,
        "doc_count": len(doc_ids),
        "embedding_dim": int(embeddings.shape[1]),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    (part_dir / "manifest_stageA.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    return part_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A: compute sentence embeddings on GPUs.")

    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Internal batch size used inside SentenceTransformer.encode(). bge-small is a small "
        "model, so 1024 barely dents modern GPU compute (visible as near-flat FLOPS utilization). "
        "Try scaling this up (4096, 8192...) until GPU memory or diminishing returns say stop - "
        "with --max-shard-size unset, a whole partition (~20k rows) is available to batch from, "
        "so there's plenty of room to try larger batches.",
    )
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--multiprocessing-start-method", default=DEFAULT_MULTIPROCESSING_START_METHOD)
    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--reader-workers", type=int, default=2)
    parser.add_argument("--writer-workers", type=int, default=2)
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=None,
        help="Max partitions open between read and write at once. Defaults to 4x the GPU count. "
        "Since whole partitions are now scheduled independently (see --max-shard-size below), this "
        "should comfortably exceed the GPU count so there's always a queued partition for a GPU "
        "worker to pick up the moment it frees up - not just exactly one per GPU.",
    )
    parser.add_argument(
        "--max-shard-size",
        type=int,
        default=0,
        help="Max rows per shard. 0 (default) means don't split a partition at all - process each "
        "partition as a single embed_shard() task, and let the GPU worker pool's own queue load-"
        "balance whole partitions across GPUs as workers free up. Only set this if partition sizes "
        "vary enough that one outsized partition could tie up a single GPU worker for a long time "
        "while others sit idle; it then splits that partition into ceil(rows/max_shard_size) pieces "
        "so other GPUs can help finish it. Don't use this to force every partition onto every GPU - "
        "that reintroduces a per-partition sync barrier (all pieces must finish before the "
        "partition can be written) for no benefit when partitions are already similar in size.",
    )
    parser.add_argument("--torch-dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument(
        "--tokenizer-threads-per-worker",
        type=int,
        default=0,
        help="Rayon thread pool size for each GPU worker's tokenizer. 0 (default) auto-picks "
        "(cpus-per-task available to this process, minus a couple reserved for reader/writer/main) "
        "divided across the GPU workers. Set this explicitly rather than relying on the tokenizers "
        "library default, which on SLURM/cgroup nodes often detects the host's full core count "
        "instead of the job's actual allocation.",
    )

    args = parser.parse_args()

    if not 0 <= args.node_id < args.num_nodes:
        raise ValueError(f"--node-id ({args.node_id}) must be in [0, {args.num_nodes})")

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = StageCheckpointManager(output_dir, STAGE, args.node_id)

    all_partitions = sorted(str(p) for p in input_dir.rglob("*.parquet"))
    assigned_partitions = assign_partitions(all_partitions, args.node_id, args.num_nodes)

    def partition_key(path: str) -> str:
        return str(Path(path).resolve().relative_to(input_dir))

    pending_partitions = [p for p in assigned_partitions if partition_key(p) not in checkpoint.completed_partitions]

    print(
        f"[stageA] node={args.node_id}/{args.num_nodes} "
        f"all={len(all_partitions)} assigned={len(assigned_partitions)} "
        f"completed={len(checkpoint.completed_partitions)} pending={len(pending_partitions)}",
        flush=True,
    )

    if not pending_partitions:
        print("[stageA] Nothing to do.", flush=True)
        return

    devices = []
    for raw in args.device:
        for item in raw.split(","):
            item = item.strip()
            if item:
                devices.append(f"cuda:{item}" if item.isdigit() else item)

    num_gpus = len(devices)

    if args.max_inflight is None:
        # 2x, not 4x: job logs showed a small partition (2.48s of real work)
        # sitting 97s in queue behind several 100+s partitions submitted
        # just before it - classic head-of-line blocking in a FIFO queue
        # against only num_gpus real workers. Doesn't change aggregate
        # throughput (still bounded by the same workers' total compute
        # time), but cuts worst-case per-partition latency and the standing
        # memory footprint (fewer partitions' texts held resident at once).
        args.max_inflight = max(1, num_gpus * 2)

    if args.tokenizer_threads_per_worker > 0:
        tokenizer_threads = args.tokenizer_threads_per_worker
    else:
        # os.sched_getaffinity reflects the cgroup/cpuset SLURM actually gave
        # this process, unlike the tokenizers library's own default sizing -
        # use that as the source of truth instead.
        try:
            available_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            available_cpus = os.cpu_count() or num_gpus
        reserved_for_io = 2  # back down from 4: that bump was compensating for
        # np.savez_compressed's zlib pass over the text array, which no longer
        # happens - write_embeddings() now writes only vectors+doc_ids,
        # uncompressed, and measured write_s dropped from ~60s to ~0.5s. With
        # writer/reader back to being genuinely lightweight, no need to hold
        # back tokenizer parallelism for them anymore.
        tokenizer_threads = max(1, (available_cpus - reserved_for_io) // max(1, num_gpus))

    mp_context = mp.get_context(args.multiprocessing_start_method)

    device_queue = mp_context.Queue()
    for device in devices:
        device_queue.put(device)

    gpu_executor = ProcessPoolExecutor(
        max_workers=num_gpus,
        initializer=init_embedding_worker,
        initargs=(args.embedding_model, args.batch_size, device_queue, args.torch_dtype, tokenizer_threads),
        mp_context=mp_context,
    )

    reader_pool = ThreadPoolExecutor(max_workers=args.reader_workers)
    writer_pool = ThreadPoolExecutor(max_workers=args.writer_workers)

    print(
        f"[stageA] gpus={num_gpus} max_inflight_partitions={args.max_inflight} "
        f"max_shard_size={args.max_shard_size or 'unsplit (whole partition per shard)'} "
        f"batch_size={args.batch_size} dtype={args.torch_dtype} "
        f"tokenizer_threads_per_worker={tokenizer_threads}",
        flush=True,
    )

    event_queue: queue.Queue = queue.Queue()
    outstanding = 0
    pending_index = 0
    completed_count = 0

    # part_key -> partition state
    accumulators: dict[str, dict[str, Any]] = {}
    # Per-partition stage timings, keyed first by read path (before part_key
    # is known) and then by part_key once the read completes. Printed at
    # write-completion so the logs show, per partition, exactly how long
    # reading vs. embedding vs. writing took - direct evidence for where
    # wall-clock time (and therefore GPU idle time) is actually going,
    # instead of inferring it from cluster-level utilization graphs.
    timings: dict[str, dict[str, float]] = {}

    def track(future, kind, context) -> None:
        nonlocal outstanding
        outstanding += 1
        future.add_done_callback(functools.partial(on_done, kind=kind, context=context))

    def on_done(future, kind, context) -> None:
        event_queue.put((kind, context, future))

    def admit_read() -> None:
        nonlocal pending_index

        if pending_index >= len(pending_partitions):
            return

        path = pending_partitions[pending_index]
        pending_index += 1

        future = reader_pool.submit(read_partition, path, str(input_dir))
        timings[path] = {"read_submit": time.time()}
        track(future, "read", (path,))

    for _ in range(min(args.max_inflight, len(pending_partitions))):
        admit_read()

    try:
        while outstanding:
            kind, context, future = event_queue.get()
            outstanding -= 1

            if kind == "read":
                (path,) = context
                data = future.result()

                part_key = data["part_key"]
                texts = data["texts"]
                doc_ids = data["doc_ids"]

                t = timings.pop(path, {"read_submit": time.time()})
                t["read_done"] = time.time()
                t["embed_submit"] = t["read_done"]
                t["doc_count"] = len(texts)
                timings[part_key] = t

                # By default a partition becomes exactly one shard - one
                # embed_shard() task, scheduled onto whichever GPU worker is
                # next free. This is scaling *across* partitions: with
                # several partitions queued (max_inflight), the pool's own
                # queue keeps every GPU independently busy instead of
                # forcing all GPUs to synchronize on the same partition
                # boundary. --max-shard-size only kicks in to break up an
                # outsized partition so it doesn't monopolize one worker.
                if args.max_shard_size > 0:
                    shard_count = max(1, (len(texts) + args.max_shard_size - 1) // args.max_shard_size)
                else:
                    shard_count = 1
                shard_size = (len(texts) + shard_count - 1) // shard_count

                shards = [
                    texts[start:start + shard_size]
                    for start in range(0, len(texts), shard_size)
                ]

                accumulators[part_key] = {
                    "part_stem": data["part_stem"],
                    "doc_ids": doc_ids,
                    "texts": texts,
                    "expected_shards": len(shards),
                    "vectors": [None] * len(shards),
                }

                print(
                    f"[stageA] embedding {part_key}: rows={len(texts)} "
                    f"shards={len(shards)}",
                    flush=True,
                )

                for shard_index, shard_texts in enumerate(shards):
                    future = gpu_executor.submit(embed_shard, shard_texts)
                    track(future, "embed", (part_key, shard_index))

            elif kind == "embed":
                part_key, shard_index = context
                # Unpack all 5 returned metrics:
                vectors, worker_device, tok_s, fwd_s, compute_s = future.result()

                acc = accumulators[part_key]
                acc["vectors"][shard_index] = vectors
                acc.setdefault("compute_s", 0.0)
                acc.setdefault("tokenize_s", 0.0)
                acc.setdefault("forward_s", 0.0)
                acc.setdefault("devices", set())

                acc["compute_s"] += compute_s
                acc["tokenize_s"] += tok_s
                acc["forward_s"] += fwd_s
                acc["devices"].add(worker_device)

                if all(v is not None for v in acc["vectors"]):
                    embeddings = np.vstack(acc["vectors"])

                    if len(embeddings) != len(acc["doc_ids"]):
                        raise RuntimeError(
                            f"Embedding count mismatch for {part_key}: "
                            f"{len(embeddings)} != {len(acc['doc_ids'])}"
                        )

                    future = writer_pool.submit(
                        write_embeddings,
                        embeddings,
                        acc["doc_ids"],
                        acc["texts"],
                        part_key,
                        acc["part_stem"],
                        str(output_dir),
                    )
                    t = timings[part_key]
                    t["embed_done"] = time.time()
                    t["write_submit"] = t["embed_done"]
                    t["compute_s"] = acc["compute_s"]
                    t["tokenize_s"] = acc["tokenize_s"]
                    t["forward_s"] = acc["forward_s"]
                    t["devices"] = ",".join(sorted(acc["devices"]))
                    track(future, "write", (part_key,))

                    del accumulators[part_key]

            elif kind == "write":
                (part_key,) = context
                completed_key = future.result()

                checkpoint.mark_completed(completed_key)
                completed_count += 1

                t = timings.pop(part_key, {})
                now = time.time()
                read_s = t.get("read_done", now) - t.get("read_submit", now)
                embed_s = t.get("embed_done", now) - t.get("embed_submit", now)
                compute_s = t.get("compute_s", 0.0)
                tokenize_s = t.get("tokenize_s", 0.0)
                forward_s = t.get("forward_s", 0.0)
                devices = t.get("devices", "unknown")
                queue_wait_s = max(0.0, embed_s - compute_s)
                write_s = now - t.get("write_submit", now)
                total_s = now - t.get("read_submit", now)
                docs = t.get("doc_count", 0)

                print(
                    f"[stageA] checkpointed {completed_key} "
                    f"({completed_count}/{len(pending_partitions)}) "
                    f"docs={docs} gpus=[{devices}] read_s={read_s:.2f} embed_s={embed_s:.2f} "
                    f"(compute_s={compute_s:.2f} [tok_s={tokenize_s:.2f} fwd_s={forward_s:.2f}] "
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