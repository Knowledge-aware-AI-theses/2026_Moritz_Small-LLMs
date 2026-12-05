#!/usr/bin/env python
"""
Generate sentence embeddings for partitioned Parquet text shards and 
auto-tune codebook vectors per partition using bisecting k-means.
"""

from __future__ import annotations

import argparse
import functools
import glob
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
import faiss
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"

# Worker globals
WORKER_MODEL = None
WORKER_BATCH_SIZE = 1024
WORKER_DEVICE: str | None = None


# ==========================================
# Worker Initialization & Embedding Helpers
# ==========================================

def init_embedding_worker(
    embedding_model_path: str,
    batch_size: int,
    device_queue: Any | None = None,
    device: str | None = None,
    torch_dtype: str = "bfloat16",
) -> None:
    global WORKER_MODEL, WORKER_BATCH_SIZE, WORKER_DEVICE
    WORKER_BATCH_SIZE = batch_size

    if device_queue is not None:
        WORKER_DEVICE = device_queue.get()
    else:
        WORKER_DEVICE = device

    model_kwargs = {}
    if WORKER_DEVICE:
        model_kwargs["device"] = WORKER_DEVICE

    # ClusterCockpit's flops_tensor metric sat flat at 0 for the entire
    # duration of every run so far -- every forward pass was running on the
    # fp32 path, never touching tensor cores, which are where the large
    # majority of an A100/H100's actual peak throughput lives. bf16 has the
    # same exponent range as fp32 (no overflow risk the way pure fp16 can
    # have), so it's a safe default for embedding inference, and it also
    # roughly halves activation memory -- worth combining with a batch-size
    # increase once this lands, since the memory headroom this frees up is
    # real, not just a byproduct.
    if torch_dtype and torch_dtype.lower() != "float32":
        import torch
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
        resolved_dtype = dtype_map.get(torch_dtype.lower())
        if resolved_dtype is None:
            raise ValueError(f"Unknown --torch-dtype '{torch_dtype}'; expected float32, float16, or bfloat16.")
        model_kwargs["model_kwargs"] = {"torch_dtype": resolved_dtype}

    WORKER_MODEL = SentenceTransformer(embedding_model_path, **model_kwargs)

    # Log the model's ACTUAL parameter dtype, not just what was requested.
    # Confirmed correct in the last run (actual_dtype=torch.bfloat16 OK) --
    # keeping this check since it's cheap and this GPU worker is now doing
    # nothing BUT the forward pass, so its precision is the only thing
    # left to verify here.
    actual_dtype = next(WORKER_MODEL.parameters()).dtype
    requested_dtype = resolved_dtype if (torch_dtype and torch_dtype.lower() != "float32") else "float32 (default)"
    dtype_ok = str(actual_dtype).endswith(torch_dtype.lower()) if torch_dtype.lower() != "float32" else "float32" in str(actual_dtype)
    print(
        f"[semantic-worker] pid={os.getpid()} device={WORKER_DEVICE or 'default'} "
        f"requested_dtype={requested_dtype} actual_dtype={actual_dtype} "
        f"{'OK' if dtype_ok else '!!! MISMATCH -- bf16/fp16 request did NOT take effect !!!'} "
        f"role=forward-only (tokenization now happens in a separate CPU pool, not here)",
        flush=True,
    )


_forward_call_count = 0

def forward_pretokenized_in_worker(features_np: dict[str, np.ndarray]) -> np.ndarray:
    """GPU-only. Receives ALREADY-tokenized tensors (as numpy arrays, for
    safe/efficient cross-process pickling) and runs ONLY the forward pass +
    pooling + normalize -- no tokenization happens in this process at all.
    This is the fix for the diagram: tokenize and forward used to be
    serialized inside encode_texts_in_worker, so a GPU sat idle during its
    OWN tokenize phase regardless of how much other work was queued
    elsewhere. Decoupling them means tokenization for the NEXT shard can
    happen concurrently with THIS shard's forward pass, on a genuinely
    different CPU pool, instead of blocking this GPU process."""
    global _forward_call_count
    if WORKER_MODEL is None:
        raise RuntimeError("Embedding worker was not properly initialized.")
    import torch

    _forward_call_count += 1
    do_time = (_forward_call_count % 20 == 1)
    if do_time:
        t0 = time.perf_counter()

    device = WORKER_MODEL.device
    n = next(iter(features_np.values())).shape[0]
    all_embeddings = []
    # Preserve the same internal batching .encode() used to do, in case a
    # shard is ever larger than WORKER_BATCH_SIZE (in practice shards have
    # been smaller than batch_size so far, meaning this loop runs once,
    # but this keeps behavior correct if that ever changes).
    for start in range(0, n, WORKER_BATCH_SIZE):
        end = start + WORKER_BATCH_SIZE
        batch_features = {k: torch.from_numpy(v[start:end]).to(device) for k, v in features_np.items()}
        with torch.no_grad():
            # WORKER_MODEL.forward() chains through the model's own
            # Transformer + Pooling modules -- the exact same forward path
            # .encode() uses internally, just invoked directly on
            # already-tokenized input instead of tokenizing first.
            out_features = WORKER_MODEL.forward(batch_features)
        embeddings = torch.nn.functional.normalize(out_features["sentence_embedding"], p=2, dim=1)
        all_embeddings.append(embeddings.cpu().numpy())

    result = np.vstack(all_embeddings).astype(np.float32)

    if do_time:
        t1 = time.perf_counter()
        print(
            f"[semantic-worker-forward-timing] pid={os.getpid()} n_texts={n} "
            f"forward_only_s={t1-t0:.3f} (tokenization no longer happens in "
            f"this process at all -- this number should now be close to "
            f"pure GPU compute time, not the ~60%+ tokenize-dominated "
            f"total we measured before this split)",
            flush=True,
        )
    return result


# Main-process tokenizer, shared across tokenize_pool threads. Loaded once
# via init_main_tokenizer() before the dispatcher loop starts. Threads (not
# a separate process pool) because HF fast tokenizers release the GIL for
# the actual batch-tokenization work, so multiple Python threads calling
# .tokenize() concurrently on this ONE shared instance get real parallelism
# without needing to pickle raw text across a process boundary.
MAIN_TOKENIZER_MODEL = None


def init_main_tokenizer(embedding_model_path: str, tokenizer_threads: int) -> None:
    global MAIN_TOKENIZER_MODEL
    # Must be set before the tokenizer is first touched -- rayon's pool
    # initializes lazily on first use and can't be resized afterward.
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(max(1, tokenizer_threads))
    # CPU only, and dtype doesn't matter -- this instance's weights are
    # never used for compute, only its tokenizer. Loading in default
    # (float32) dtype avoids any CPU/bf16 compatibility concerns entirely.
    MAIN_TOKENIZER_MODEL = SentenceTransformer(embedding_model_path, device="cpu")
    is_fast_tokenizer = getattr(MAIN_TOKENIZER_MODEL.tokenizer, "is_fast", "unknown")
    print(
        f"[semantic-tokenizer] pid={os.getpid()} loaded shared CPU tokenizer "
        f"max_seq_length={MAIN_TOKENIZER_MODEL.max_seq_length} "
        f"tokenizer_threads={tokenizer_threads} is_fast_tokenizer={is_fast_tokenizer} "
        f"{'!!! SLOW TOKENIZER -- RAYON_NUM_THREADS has NO effect !!!' if is_fast_tokenizer is False else ''}",
        flush=True,
    )


_tokenize_call_count = 0

def tokenize_shard(texts: list[str]) -> dict[str, np.ndarray]:
    """CPU-only. Tokenizes a shard of texts on the shared main-process
    tokenizer. Returns numpy arrays (not torch tensors) -- numpy pickles
    safely and efficiently across the ProcessPoolExecutor boundary to the
    GPU workers; torch tensors CAN be pickled too, but numpy avoids any
    device-context/sharing-strategy edge cases entirely."""
    global _tokenize_call_count
    if MAIN_TOKENIZER_MODEL is None:
        raise RuntimeError("Main tokenizer was not initialized before use.")

    _tokenize_call_count += 1
    do_time = (_tokenize_call_count % 20 == 1)
    if do_time:
        t0 = time.perf_counter()

    features = MAIN_TOKENIZER_MODEL.tokenize(texts)
    result = {k: v.numpy() for k, v in features.items()}

    if do_time:
        t1 = time.perf_counter()
        total_chars = sum(len(t) for t in texts)
        seq_len = result["input_ids"].shape[1] if "input_ids" in result else "n/a"
        print(
            f"[semantic-tokenize-timing] n_texts={len(texts)} total_chars={total_chars} "
            f"avg_chars_per_doc={total_chars/max(1,len(texts)):.0f} tokenized_seq_len={seq_len} "
            f"tokenize_s={t1-t0:.3f} (this is now the ONLY place tokenization happens -- "
            f"compare against forward_only_s in [semantic-worker-forward-timing] lines to "
            f"see the two stages' independent throughput now that they're decoupled)",
            flush=True,
        )
    return result


def init_postprocess_worker(faiss_threads_per_worker: int) -> None:
    """Initializer for CPU post-processing processes running FAISS k-means.
    Each of these is a full OS process (unlike the encode workers' shared
    tokenizer threads), so its thread budget needs to be sized against
    *physical* cores, accounting for SMT, and against how many of these
    processes + GPU-encode workers are running concurrently -- see the sh
    script's CPU-budget calculation."""
    os.environ["OMP_NUM_THREADS"] = str(faiss_threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(faiss_threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(faiss_threads_per_worker)
    faiss.omp_set_num_threads(faiss_threads_per_worker)

# ==========================================
# Vector Normalization & Codebook Auto-tuning
# ==========================================

def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _single_cluster_stat(
    cluster_id: int,
    member_vectors: np.ndarray,
    center: np.ndarray,
) -> dict[str, float | int]:
    """Stats for exactly one cluster. Split out from cluster_cosine_stats so
    a split step (which only ever changes two clusters) can refresh just
    those two entries in the cache instead of recomputing every cluster."""
    member_count = int(member_vectors.shape[0])
    if member_count == 0:
        return {
            "cluster_id": cluster_id,
            "member_count": 0,
            "mean_cosine": 0.0,
            "min_cosine": 0.0,
            "p10_cosine": 0.0,
            "median_cosine": 0.0,
        }

    normalized_members = normalize_vectors(member_vectors)
    center_norm = np.linalg.norm(center)
    normalized_center = center / (center_norm if center_norm != 0 else 1.0)
    similarities = normalized_members @ normalized_center

    return {
        "cluster_id": cluster_id,
        "member_count": member_count,
        "mean_cosine": float(np.mean(similarities)),
        "min_cosine": float(np.min(similarities)),
        "p10_cosine": float(np.percentile(similarities, 10)),
        "median_cosine": float(np.median(similarities)),
    }


def cluster_cosine_stats(
    input_vectors: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
) -> list[dict[str, float | int]]:
    cluster_rows = []
    for cluster_id in range(len(centers)):
        member_mask = labels == cluster_id
        cluster_rows.append(_single_cluster_stat(cluster_id, input_vectors[member_mask], centers[cluster_id]))
    return cluster_rows


def fit_faiss_kmeans(
    vectors: np.ndarray,
    cluster_count: int,
    max_iter: int = 100,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """FAISS k-means. Vectors are already L2-normalized (bge embeddings come
    out of encode_texts_in_worker with normalize_embeddings=True), so
    spherical=True makes the objective FAISS optimizes (squared Euclidean
    distance between normalized vectors) directly consistent with the
    cosine-similarity quality stat this module tunes against."""
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    dim = vectors.shape[1]

    kmeans = faiss.Kmeans(
        dim,
        cluster_count,
        niter=max_iter,
        seed=seed,
        spherical=True,
        verbose=False,
        # FAISS by default subsamples down to max_points_per_centroid=256
        # per cluster before training -- fine for a rough initial fit, but
        # wrong here: splits should use every point in the cluster being
        # split, not a 256-point subsample of it. min_points_per_centroid=1
        # just silences the "too few points" warning for small splits; the
        # caller already refuses to split anything with <2 members.
        max_points_per_centroid=max(len(vectors), 256),
        min_points_per_centroid=1,
    )
    kmeans.train(vectors)

    centers = kmeans.centroids.reshape(cluster_count, dim).astype(np.float32)
    _, labels = kmeans.index.search(vectors, 1)
    return centers, labels.reshape(-1).astype(np.int32)


def auto_tune_codebook(
    input_vectors: np.ndarray,
    max_clusters: int = 512,
    initial_clusters: int = 1,
    target_cosine: float = 0.8,
    quality_stat: str = "p10",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    stat_field = {
        "mean": "mean_cosine",
        "min": "min_cosine",
        "p10": "p10_cosine",
        "median": "median_cosine",
    }[quality_stat]

    num_vecs = len(input_vectors)
    if num_vecs <= initial_clusters:
        return input_vectors, np.arange(num_vecs, dtype=np.int32), {"stop_reason": "small_sample"}

    if initial_clusters == 1:
        centers = np.mean(input_vectors, axis=0, keepdims=True).astype(np.float32)
        labels = np.zeros(num_vecs, dtype=np.int32)
    else:
        centers, labels = fit_faiss_kmeans(input_vectors, initial_clusters)

    # Cache per-cluster stats across iterations. A split only ever changes
    # the membership/center of the cluster being split and its new sibling
    # -- every other cluster's stats are untouched -- so after the initial
    # full pass we only ever refresh those two entries instead of
    # recomputing stats for all clusters on every iteration (previously
    # O(final_cluster_count) work repeated on every one of up to
    # max_clusters splits).
    stats_by_cluster = {s["cluster_id"]: s for s in cluster_cosine_stats(input_vectors, centers, labels)}

    split_count = 0
    stop_reason = "target_reached"

    while True:
        nonempty = [s for s in stats_by_cluster.values() if s["member_count"] > 0]
        worst_cluster = min(nonempty, key=lambda x: x[stat_field])

        if worst_cluster[stat_field] >= target_cosine:
            break
        if len(centers) >= max_clusters:
            stop_reason = "max_clusters_reached"
            break
        if worst_cluster["member_count"] < 2:
            stop_reason = "cluster_too_small_to_split"
            break

        c_id = int(worst_cluster["cluster_id"])
        members_idx = np.flatnonzero(labels == c_id)
        subcenters, sublabels = fit_faiss_kmeans(input_vectors[members_idx], 2, seed=split_count + 1)

        if len(set(sublabels.tolist())) < 2:
            stop_reason = "split_collapsed"
            break

        new_c_id = len(centers)
        centers[c_id] = subcenters[0]
        centers = np.vstack([centers, subcenters[1]])
        labels[members_idx[sublabels == 0]] = c_id
        labels[members_idx[sublabels == 1]] = new_c_id
        split_count += 1

        # Refresh stats for only the two clusters that just changed.
        for cid in (c_id, new_c_id):
            member_mask = labels == cid
            stats_by_cluster[cid] = _single_cluster_stat(cid, input_vectors[member_mask], centers[cid])

    return normalize_vectors(centers), labels, {
        "stop_reason": stop_reason,
        "splits": split_count,
        "final_cluster_count": len(centers),
    }


# ==========================================
# Checkpoint Tracker
# ==========================================

class EmbeddingsCheckpointManager:
    def __init__(self, output_dir: Path, node_id: int = 0):
        # Per-node checkpoint file for WRITES: with multiple nodes/array-tasks
        # sharing the same output_dir, a single shared checkpoint.json would
        # race on writes (each node loads once, last-write-wins on save,
        # silently clobbering other nodes' completed lists). Each node only
        # ever writes to its own file.
        self.output_dir = output_dir
        self.ckpt_path = output_dir / f"checkpoint_node_{node_id:03d}.json"
        self.completed_partitions: set[str] = set()
        self._load_all()

    def _load_all(self):
        # For READS/resume, union every checkpoint_node_*.json in the output
        # dir, not just this node's own file. assign_partitions uses
        # all_partitions[node_id::num_nodes] -- if num_nodes ever changes
        # between runs (e.g. going from 4 nodes to 8), a given partition can
        # land on a *different* node_id than the one that already completed
        # it. Reading only this node's file would miss that and silently
        # redo already-finished work; unioning across all files is correct
        # regardless of how many times the node count has changed.
        for ckpt_file in sorted(self.output_dir.glob("checkpoint_node_*.json")):
            try:
                with open(ckpt_file, "r", encoding="utf-8") as f:
                    self.completed_partitions.update(json.load(f))
            except (json.JSONDecodeError, OSError) as e:
                print(f"[semantic-index] WARNING: could not read {ckpt_file} ({e}); skipping it for resume purposes.", flush=True)

    def mark_completed(self, partition_key: str):
        self.completed_partitions.add(partition_key)
        tmp_ckpt = self.ckpt_path.with_suffix(".tmp")
        with open(tmp_ckpt, "w", encoding="utf-8") as f:
            json.dump(list(self.completed_partitions), f)
        tmp_ckpt.replace(self.ckpt_path)


def assign_partitions(all_partitions: list[str], node_id: int, num_nodes: int) -> list[str]:
    """Deterministically split the sorted partition list across nodes."""
    return all_partitions[node_id::num_nodes]


# ==========================================
# Pipeline Stages (run off the GPU-dispatch thread)
# ==========================================
#
# The original loop was: read -> encode (GPU) -> codebook tune (CPU) ->
# write outputs (CPU/disk) -> next partition's read. Every non-GPU stage
# blocked the GPU worker pool, which is the main cause of low GPU
# utilization when the model itself is small/fast. These two helpers let
# reading run ahead of the current partition's encode, and let codebook
# tuning + disk writes run in the background while the *next* partition
# is already being encoded on the GPUs.

def read_partition(p_path: str, part_key: str, part_stem: str) -> dict:
    """CPU/disk-bound. Runs in a background thread, one partition ahead of
    whatever is currently being encoded, so the GPU pool never waits on it."""
    df = pd.read_parquet(p_path)
    texts = df["text"].tolist()

    if "doc_id" in df.columns:
        doc_ids = df["doc_id"].astype(str).tolist()
    else:
        print(
            f"[semantic-index] WARNING: partition '{part_key}' has no 'doc_id' "
            f"column -- falling back to synthetic ids '{part_stem}_<row>'. "
            f"Check the upstream stage (03_alt_subcorpus) if this is unexpected.",
            flush=True,
        )
        doc_ids = [f"{part_stem}_{i}" for i in range(len(texts))]

    return {
        "part_key": part_key,
        "part_stem": part_stem,
        "doc_count": len(df),
        "texts": texts,
        "doc_ids": doc_ids,
    }


def postprocess_partition(
    embeddings: np.ndarray,
    doc_ids: list[str],
    texts: list[str],
    part_key: str,
    part_stem: str,
    doc_count: int,
    output_dir: Path,
    max_codebook_size: int,
    target_cosine: float,
    quality_stat: str,
) -> str:
    """CPU-bound (FAISS k-means) + disk-bound (npz/parquet writes). Runs in a
    background thread pool so the GPU pool can move on to encoding the next
    partition immediately instead of waiting for this to finish."""
    codebook_vectors, cluster_labels, tune_summary = auto_tune_codebook(
        embeddings,
        max_clusters=max_codebook_size,
        target_cosine=target_cosine,
        quality_stat=quality_stat,
    )

    part_out_dir = output_dir / part_stem
    part_out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        part_out_dir / "embeddings.npz",
        vectors=embeddings,
        doc_ids=np.array(doc_ids, dtype=object),
    )
    np.savez_compressed(
        part_out_dir / "codebook.npz",
        vectors=codebook_vectors,
        labels=cluster_labels,
    )

    mapping_df = pd.DataFrame({
        "row_idx": np.arange(len(doc_ids), dtype=np.int64),
        "doc_id": doc_ids,
        "text": texts,
        "cluster_id": cluster_labels.astype(np.int64),
    })
    mapping_df.to_parquet(part_out_dir / "mapping.parquet", index=False)

    manifest = {
        "partition": part_key,
        "doc_count": doc_count,
        "embedding_dim": int(embeddings.shape[1]),
        "codebook_clusters": int(codebook_vectors.shape[0]),
        "auto_tune_summary": tune_summary,
        "mapping_file": "mapping.parquet",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(part_out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Checkpointing happens back in the main process (see drain_postprocess),
    # not here: ckpt_mgr can't safely cross a ProcessPoolExecutor boundary --
    # each worker would get its own disconnected copy, and a threading.Lock
    # isn't even picklable, so this used to crash on the first submit().
    print(f"[semantic-index] Postprocessing done: {part_key}", flush=True)
    return part_key


# ==========================================
# Main Orchestration Routine
# ==========================================

class PartitionAccumulator:
    """Tracks a single partition's shard-encode results as they complete,
    which can happen in any order once shards are submitted without a
    per-partition join. Not shared across threads -- only ever touched
    from the single dispatcher loop in main(), so no locking needed."""

    __slots__ = ("part_key", "part_stem", "doc_count", "texts", "doc_ids", "expected_shards", "shard_results")

    def __init__(self, part_key: str, part_stem: str, doc_count: int, texts: list[str], doc_ids: list[str], expected_shards: int):
        self.part_key = part_key
        self.part_stem = part_stem
        self.doc_count = doc_count
        self.texts = texts
        self.doc_ids = doc_ids
        self.expected_shards = expected_shards
        self.shard_results: dict[int, np.ndarray] = {}

    def add_shard(self, shard_index: int, vectors: np.ndarray) -> bool:
        """Returns True once every expected shard has arrived."""
        self.shard_results[shard_index] = vectors
        return len(self.shard_results) == self.expected_shards

    def assemble(self) -> np.ndarray:
        # Shards are contiguous slices in original text order; sorting by
        # shard_index (not arrival order) reconstructs doc order regardless
        # of which shard actually finished first.
        ordered = [self.shard_results[i] for i in sorted(self.shard_results)]
        return np.vstack(ordered).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings & codebook vectors per partition.")
    parser.add_argument("--input-dir", required=True, help="Path containing input Parquet partitions.")
    parser.add_argument("--output-dir", required=True, help="Directory to save embeddings and codebooks.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", action="append", help="GPU devices e.g. cuda:0")
    parser.add_argument("--max-codebook-size", type=int, default=512)
    parser.add_argument("--target-cosine", type=float, default=0.8)
    parser.add_argument("--quality-stat", choices=("min", "p10", "mean", "median"), default="p10")
    parser.add_argument("--multiprocessing-start-method", default=DEFAULT_MULTIPROCESSING_START_METHOD)
    parser.add_argument("--node-id", type=int, default=0, help="0-indexed ID of this node (multi-node sharding).")
    parser.add_argument("--num-nodes", type=int, default=1, help="Total number of nodes splitting the partition list.")
    parser.add_argument("--reader-workers", type=int, default=2, help="Threads prefetching upcoming partitions' parquet files.")
    parser.add_argument("--postprocess-workers", type=int, default=4, help="Processes running codebook auto-tuning (FAISS) + disk writes concurrently with GPU encoding.")
    parser.add_argument("--faiss-threads-per-worker", type=int, default=1, help="OMP/MKL/FAISS thread count *within* each postprocess process. Size against physical cores, not logical hwthreads -- see sh script.")
    parser.add_argument("--max-inflight-postprocess", type=int, default=8, help="Read-ahead depth: how many partitions can be concurrently somewhere in the read/encode/postprocess pipeline at once. This is the only backpressure knob in the streaming pipeline -- it bounds memory (partition text + in-progress embeddings resident at a time) without ever forcing one partition to finish a stage before another can start that same stage.")
    parser.add_argument("--shards-per-worker", type=int, default=4, help="Split each partition's texts into (num_workers * this) chunks instead of exactly num_workers. Smaller, more numerous chunks let the executor load-balance around uneven document lengths, instead of every GPU worker blocking until the slowest of exactly 8 equal-count shards finishes.")
    parser.add_argument("--torch-dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"], help="Precision for the embedding model's forward pass. bf16/fp16 use tensor cores (much higher real throughput on A100/H100-class GPUs); float32 does not. Default bfloat16 -- flip to float32 only if you suspect precision-related quality regressions in the embeddings.")
    parser.add_argument("--tokenizer-threads", type=int, default=1, help="Thread count for HuggingFace tokenizers' own Rust/rayon thread pool (batch tokenization) -- separate from OMP_NUM_THREADS, which only affects PyTorch/BLAS.")
    parser.add_argument("--tokenize-workers", type=int, default=4, help="Number of Python threads concurrently submitting tokenize calls to the shared tokenizer. Real parallelism comes from --tokenizer-threads (rayon); this just keeps multiple calls in flight so rayon has enough concurrent work to schedule across, and lets tokenization for shard N+1 proceed while shard N is being handed off to the GPU pool.")
    args = parser.parse_args()

    if not (0 <= args.node_id < args.num_nodes):
        raise ValueError(f"--node-id ({args.node_id}) must be in [0, --num-nodes) = [0, {args.num_nodes})")

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_mgr = EmbeddingsCheckpointManager(output_dir, args.node_id)

    # Recursive glob: topic_based_filter.py writes partitions nested under
    # worker_<id>/partition_NNNNN.parquet, not flat under input_dir.
    all_partition_files = sorted(str(p) for p in input_dir.rglob("*.parquet"))

    # Partition basenames repeat across worker_* subdirectories (each
    # worker restarts its own partition_00000.parquet numbering), so the
    # relative path -- not the bare filename -- is the unique key used for
    # both checkpointing and output-directory naming below.
    my_partition_files = assign_partitions(all_partition_files, args.node_id, args.num_nodes)

    def partition_key(p_path: str) -> str:
        return str(Path(p_path).resolve().relative_to(input_dir))

    pending_partitions = [p for p in my_partition_files if partition_key(p) not in ckpt_mgr.completed_partitions]

    print(
        f"[semantic-index] [node {args.node_id}/{args.num_nodes}] "
        f"Total partitions (all nodes): {len(all_partition_files)}, "
        f"Assigned to this node: {len(my_partition_files)}, "
        f"Completed: {len(ckpt_mgr.completed_partitions)}, "
        f"Pending: {len(pending_partitions)}"
    )

    if not pending_partitions:
        print(f"[semantic-index] [node {args.node_id}] All assigned partitions are processed. Exiting.")
        return

    # Parse GPU devices
    devices = []
    for raw in args.device or []:
        for item in raw.split(","):
            item = item.strip()
            if item:
                devices.append(f"cuda:{item}" if item.isdigit() else item)

    mp_context = mp.get_context(args.multiprocessing_start_method)
    device_queue = mp_context.Queue()
    for d in devices:
        device_queue.put(d)

    num_workers = max(1, len(devices))
    gpu_executor = ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=init_embedding_worker,
        initargs=(args.embedding_model, args.batch_size, device_queue if devices else None, None, args.torch_dtype),
        mp_context=mp_context,
    )

    # Shared CPU tokenizer + its thread pool. Tokenization used to happen
    # INSIDE each GPU worker's own encode() call, serialized before the
    # forward pass -- meaning a GPU sat idle during its own tokenize phase
    # no matter how much other work was queued elsewhere, since
    # ProcessPoolExecutor hands one task to one worker and that worker did
    # both phases back-to-back. Decoupling them means tokenization for the
    # NEXT shard can happen on this separate pool while THIS shard's
    # forward pass runs on the GPU, genuinely overlapping the two stages
    # instead of just interleaving different partitions' copies of the
    # same serialized stage.
    init_main_tokenizer(args.embedding_model, args.tokenizer_threads)
    tokenize_pool = ThreadPoolExecutor(max_workers=args.tokenize_workers)

    # Reader thread pool: reads partition N+1's parquet while partition N is
    # being encoded on the GPUs, so the GPU pool is never waiting on disk/pandas.
    # Postprocess thread pool: runs codebook auto-tuning (FAISS, CPU) and
    # writes output files for partition N while partition N+1 is already
    # being encoded on the GPUs, so the GPU pool is never waiting on that
    # CPU/disk work either. 2 workers gives it a little slack to catch up
    # if one partition's codebook tuning runs long.
    READER_WORKERS = args.reader_workers
    POSTPROCESS_WORKERS = args.postprocess_workers

    reader_pool = ThreadPoolExecutor(max_workers=READER_WORKERS)
    post_pool = ProcessPoolExecutor(
        max_workers=POSTPROCESS_WORKERS,
        initializer=init_postprocess_worker,
        initargs=(args.faiss_threads_per_worker,),
        mp_context=mp_context,
    )

    def build_keys(p_path: str) -> tuple[str, str]:
        pk = partition_key(p_path)
        return pk, pk.replace(os.sep, "__").rsplit(".", 1)[0]

    # read_ahead: how many partitions are concurrently somewhere in the
    # read -> encode -> postprocess pipeline at once. This is the ONLY
    # backpressure knob -- it bounds how much partition text/embeddings sit
    # in memory at a time, without ever forcing one partition's stages to
    # finish before another partition's stages can start. Reusing
    # --max-inflight-postprocess for this (same CLI flag, same sh-script
    # default of postprocess_workers*2) rather than adding a new flag,
    # since the concept is the direct generalization of what that flag
    # used to bound.
    READ_AHEAD = max(1, args.max_inflight_postprocess)

    try:
        pending_idx = 0
        accumulators: dict[str, PartitionAccumulator] = {}

        # Callback-driven event queue instead of repeatedly calling
        # wait(list_of_all_outstanding_futures). wait() re-registers a
        # completion callback against EVERY future in the list on every
        # single call -- O(outstanding_count) work per loop iteration.
        # With hundreds of shard futures outstanding at once (READ_AHEAD
        # partitions x shards_per_partition), that adds up. add_done_callback
        # registers once, at submission time, and the callback (run by the
        # executor's own internal thread) just pushes an (kind, ctx, future)
        # tuple onto a thread-safe queue.Queue -- O(1) per event, and the
        # single-threaded dispatcher below just drains that queue.
        event_queue: "queue.Queue[tuple]" = queue.Queue()
        outstanding_count = 0

        def on_done(fut, kind, ctx):
            # Runs in the executor's internal callback thread, not the
            # dispatcher thread -- keep this minimal and exception-safe.
            # fut.result() is deliberately NOT called here; it's called in
            # the single-threaded dispatcher loop below so exceptions
            # propagate there, not silently swallowed by the callback
            # machinery (concurrent.futures logs, doesn't raise, if a
            # done-callback itself raises).
            event_queue.put((kind, ctx, fut))

        def track(fut, kind, ctx) -> None:
            nonlocal outstanding_count
            outstanding_count += 1
            fut.add_done_callback(functools.partial(on_done, kind=kind, ctx=ctx))

        def admit_next_read() -> None:
            nonlocal pending_idx
            if pending_idx >= len(pending_partitions):
                return
            p_path = pending_partitions[pending_idx]
            pending_idx += 1
            part_key, part_stem = build_keys(p_path)
            fut = reader_pool.submit(read_partition, p_path, part_key, part_stem)
            track(fut, "read", (part_key,))

        # Prime the pipeline: get READ_AHEAD partitions' reads in flight
        # right away instead of one at a time.
        for _ in range(min(READ_AHEAD, len(pending_partitions))):
            admit_next_read()

        total_pending = len(pending_partitions)
        completed_count = 0

        while outstanding_count > 0:
            kind, ctx, fut = event_queue.get()
            outstanding_count -= 1

            if kind == "read":
                (part_key,) = ctx
                read_result = fut.result()
                texts = read_result["texts"]
                doc_ids = read_result["doc_ids"]
                doc_count = read_result["doc_count"]
                part_stem = read_result["part_stem"]

                print(f"[semantic-index] [node {args.node_id}] Encoding partition: {part_key} ...", flush=True)

                # Split into more, smaller chunks than num_workers so
                # ProcessPoolExecutor's own scheduling load-balances
                # around uneven document lengths within a partition --
                # unrelated to (and stacked on top of) the fact that
                # partitions themselves no longer block each other below.
                shard_chunk_count = min(len(texts), max(1, num_workers * args.shards_per_worker))
                shard_size = (len(texts) + shard_chunk_count - 1) // shard_chunk_count
                shard_slices = [texts[s:s + shard_size] for s in range(0, len(texts), shard_size)]

                accumulators[part_key] = PartitionAccumulator(
                    part_key, part_stem, doc_count, texts, doc_ids, len(shard_slices)
                )
                for shard_index, shard_texts in enumerate(shard_slices):
                    tfut = tokenize_pool.submit(tokenize_shard, shard_texts)
                    track(tfut, "tokenize", (part_key, shard_index))

                # NOTE: do NOT admit_next_read() here. Reading a parquet
                # file is fast and completely decoupled from how slow
                # encode+postprocess is downstream -- admitting a new
                # read every time *any* read finishes let the reader
                # race arbitrarily far ahead of the pipeline regardless
                # of READ_AHEAD, since "a read completed" says nothing
                # about whether earlier partitions have actually
                # drained. That's what caused unbounded memory growth
                # to OOM even with MAX_INFLIGHT_POSTPROCESS set low.
                # The correct gate is in the "post" branch below: only
                # admit a new partition once an existing one is fully
                # done (read + encode + postprocess), so READ_AHEAD
                # actually bounds how many partitions' texts/embeddings
                # are resident at once.

            elif kind == "tokenize":
                part_key, shard_index = ctx
                features_np = fut.result()
                # Hand pre-tokenized tensors to the GPU pool -- this is the
                # actual fix: the GPU pool now receives ready-to-compute
                # tensors and does nothing but the forward pass. Tokenizing
                # the NEXT shard already happens on tokenize_pool while
                # THIS shard's forward pass runs on the GPU, instead of
                # both phases being serialized inside one GPU worker.
                ffut = gpu_executor.submit(forward_pretokenized_in_worker, features_np)
                track(ffut, "forward", (part_key, shard_index))

            elif kind == "forward":
                part_key, shard_index = ctx
                vectors = fut.result()
                acc = accumulators[part_key]
                is_last_shard = acc.add_shard(shard_index, vectors)

                if is_last_shard:
                    embeddings = acc.assemble()
                    # Hard guard: never let a partial/misaligned batch
                    # silently write vectors that don't line up 1:1
                    # with doc_ids.
                    assert embeddings.shape[0] == len(acc.doc_ids), (
                        f"Embedding count ({embeddings.shape[0]}) != doc_id count "
                        f"({len(acc.doc_ids)}) for partition {part_key}; refusing to "
                        f"write a misaligned sentence-to-vector mapping."
                    )
                    pfut = post_pool.submit(
                        postprocess_partition,
                        embeddings, acc.doc_ids, acc.texts, acc.part_key, acc.part_stem, acc.doc_count,
                        output_dir, args.max_codebook_size, args.target_cosine, args.quality_stat,
                    )
                    track(pfut, "post", (part_key,))
                    del accumulators[part_key]

            elif kind == "post":
                (part_key,) = ctx
                completed_key = fut.result()  # raises here if postprocessing for that partition failed
                ckpt_mgr.mark_completed(completed_key)
                completed_count += 1
                print(
                    f"[semantic-index] Checkpointed: {completed_key} "
                    f"({completed_count}/{total_pending})", flush=True
                )
                # This partition is fully done end-to-end -- ONLY now
                # free up its slot in the pipeline by admitting the next
                # pending partition's read. This is what actually
                # enforces "at most READ_AHEAD partitions resident at
                # once", rather than "at most READ_AHEAD reads
                # outstanding" (which bounded nothing useful).
                admit_next_read()

    finally:
        reader_pool.shutdown(wait=True, cancel_futures=True)
        tokenize_pool.shutdown(wait=True, cancel_futures=True)
        gpu_executor.shutdown(wait=True, cancel_futures=True)
        post_pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()