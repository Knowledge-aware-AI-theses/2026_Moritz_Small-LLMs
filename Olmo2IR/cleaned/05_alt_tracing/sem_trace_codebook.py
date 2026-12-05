from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp

try:
    _libc = ctypes.CDLL("libc.so.6")
except OSError:
    _libc = None


def trim_host_memory() -> None:
    """Force Python's cyclic GC to run and ask glibc to release freed heap arenas."""
    gc.collect()
    if _libc is not None:
        _libc.malloc_trim(0)


# --------------------------------------------------------------------------
# Partition discovery / assignment
# --------------------------------------------------------------------------

def discover_partition_dirs(index_dir: Path) -> list[Path]:
    """Discover Stage B partition directories."""
    return sorted(p for p in index_dir.iterdir() if p.is_dir() and (p / "codebook.npz").exists())


def assign_partitions(items: list[Any], rank: int, num_workers: int) -> list[Any]:
    """Round-robin sharding across workers."""
    return items[rank::num_workers]


def load_partition_with_recovery(stage_a_dir: Path, recovery_dir: Path | None, pname: str):
    """Load primary and optional recovery embeddings for a partition."""
    primary_path = stage_a_dir / pname / "embeddings.npz"
    primary_npz = np.load(primary_path, allow_pickle=True)
    
    vecs = primary_npz["vectors"]
    doc_ids = list(primary_npz["doc_ids"])
    chunk_ids = [0] * len(doc_ids)
    
    if recovery_dir is not None:
        rec_path = recovery_dir / pname / "recovery_embeddings.npz"
        if rec_path.exists():
            rec_npz = np.load(rec_path, allow_pickle=True)
            vecs = np.concatenate([vecs, rec_npz["vectors"]], axis=0)
            doc_ids.extend(list(rec_npz["doc_ids"]))
            chunk_ids.extend(list(rec_npz["chunk_ids"]))
            
    return vecs, doc_ids, chunk_ids


# --------------------------------------------------------------------------
# Routing fingerprint
# --------------------------------------------------------------------------

def routing_fingerprint(routing_for_assigned: dict[str, dict[int, list[int]]]) -> str:
    """Create a deterministic fingerprint of a Phase-2 routing table."""
    canonical = []
    for partition_name in sorted(routing_for_assigned):
        clusters = routing_for_assigned[partition_name]
        cluster_entries = []
        for cluster_id in sorted(clusters):
            query_indices = list(clusters[cluster_id])
            cluster_entries.append([int(cluster_id), query_indices])
        canonical.append([partition_name, cluster_entries])

    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def codebook_fingerprint(partition_dirs: list[Path]) -> str:
    """
    Deterministic fingerprint of which codebook.npz files a Phase-1
    routing pass was computed against, keyed by mtime rather than content
    hash - a single stat() per partition, sufficient since
    04b_build_codebooks.py always rewrites codebook.npz whenever it
    rebuilds a partition (see its own recovery_mtime staleness fix).

    Without this, a saved routing checkpoint/final result only records
    partition_names/codebook_top_k/num_queries - none of which change
    when Stage B rebuilds a partition's codebook with corrected data
    (same partitions, same CLI args, same queries). A stale Phase 1
    routing result would then be silently reused on the next run, and
    since Phase 2's own staleness check (routing_fingerprint above) only
    detects a change relative to the routing data it's actually given,
    that staleness would cascade straight through Phase 2 too - the same
    failure mode 04b_build_codebooks.py had before it compared
    recovery_mtime instead of just recovery_chunk_count.
    """
    entries = []
    for p in partition_dirs:
        codebook_path = p / "codebook.npz"
        try:
            mtime = codebook_path.stat().st_mtime
        except OSError:
            mtime = None
        entries.append([p.name, mtime])

    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------
# Vectorized running top-k merge
# --------------------------------------------------------------------------

def update_running_topk(
    top_scores: torch.Tensor,
    top_part_idx: torch.Tensor,
    top_row_idx: torch.Tensor,
    new_sims: torch.Tensor,
    new_part_id: torch.Tensor,
    new_row_id: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge newly-computed similarities into the running top-k."""
    chunk = new_sims.shape[0]
    device = new_sims.device

    k_eff = min(top_k, new_sims.shape[1])
    new_scores, new_pos = torch.topk(new_sims, k=k_eff, dim=1)

    new_part = new_part_id[new_pos]
    new_row = new_row_id[new_pos]

    if k_eff < top_k:
        pad = top_k - k_eff
        pad_scores = torch.full((chunk, pad), -float("inf"), device=device)
        pad_idx = torch.full((chunk, pad), -1, dtype=torch.long, device=device)
        new_scores = torch.cat([new_scores, pad_scores], dim=1)
        new_part = torch.cat([new_part, pad_idx], dim=1)
        new_row = torch.cat([new_row, pad_idx], dim=1)

    combined_scores = torch.cat([top_scores, new_scores], dim=1)
    combined_part = torch.cat([top_part_idx, new_part], dim=1)
    combined_row = torch.cat([top_row_idx, new_row], dim=1)

    merged_scores, merge_pos = torch.topk(combined_scores, k=top_k, dim=1)
    merged_part = torch.gather(combined_part, 1, merge_pos)
    merged_row = torch.gather(combined_row, 1, merge_pos)

    return (merged_scores, merged_part, merged_row)


def merge_worker_topk(
    worker_results: list[dict[str, Any]],
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge disjoint-partition per-worker top-k results."""
    score_blocks = []
    name_blocks = []
    row_blocks = []

    for wr in worker_results:
        scores = wr["top_scores"]
        part_local = wr["top_part_idx"]
        row_idx = wr["top_row_idx"]

        names = np.array(wr["partition_names"] + [""], dtype=object)
        safe_local = np.where(part_local < 0, len(wr["partition_names"]), part_local)

        score_blocks.append(scores)
        name_blocks.append(names[safe_local])
        row_blocks.append(row_idx)

    combined_scores = np.concatenate(score_blocks, axis=1)
    combined_names = np.concatenate(name_blocks, axis=1)
    combined_rows = np.concatenate(row_blocks, axis=1)

    order = np.argsort(-combined_scores, axis=1, kind="stable")[:, :top_k]

    final_scores = np.take_along_axis(combined_scores, order, axis=1)
    final_names = np.take_along_axis(combined_names, order, axis=1)
    final_rows = np.take_along_axis(combined_rows, order, axis=1)

    return (final_scores, final_names, final_rows)


# ==========================================================================
# PHASE 1
# ==========================================================================

def codebook_worker(
    rank: int,
    gpu_id: int,
    assigned_partition_dirs: list[str],
    query_vectors_np: np.ndarray,
    codebook_top_k: int,
    query_batch_size: int,
    partitions_per_batch: int,
    result_queue: mp.Queue,
    cache_dir: Path,
    checkpoint_every_batches: int,
) -> None:

    device = torch.device(f"cuda:{gpu_id}")
    q_vecs = torch.from_numpy(query_vectors_np).to(device=device, dtype=torch.float32)
    num_queries = q_vecs.shape[0]

    partition_dirs = [Path(p) for p in assigned_partition_dirs]
    partition_names = [p.name for p in partition_dirs]
    cb_fingerprint = codebook_fingerprint(partition_dirs)

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = cache_dir / f"codebook_routing_rank_{rank}.pt"
    final_file = cache_dir / f"codebook_routing_final_rank_{rank}.pt"

    def _matches_current_run(payload: dict) -> bool:
        return (
            payload.get("partition_names") == partition_names
            and payload.get("codebook_top_k") == codebook_top_k
            and payload.get("num_queries") == num_queries
            and payload.get("codebook_fingerprint") == cb_fingerprint
        )

    if final_file.exists():
        final = torch.load(final_file, map_location=device)
        if _matches_current_run(final):
            print(f"[codebook-gpu:{gpu_id}] Loaded fully-completed routing pass from {final_file}.", flush=True)
            result_queue.put({
                "rank": rank,
                "partition_names": partition_names,
                "top_scores": final["top_scores"].cpu().numpy(),
                "top_part_idx": final["top_part_idx"].cpu().numpy(),
                "top_row_idx": final["top_row_idx"].cpu().numpy(),
            })
            return

    resumed = False
    if ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=device)
        if _matches_current_run(ckpt):
            top_scores = ckpt["top_scores"].to(device)
            top_part_idx = ckpt["top_part_idx"].to(device)
            top_row_idx = ckpt["top_row_idx"].to(device)
            i = ckpt["next_i"]
            batch_count = ckpt["batch_count"]
            resumed = True
            print(f"[codebook-gpu:{gpu_id}] Resumed routing pass from checkpoint.", flush=True)

    if not resumed:
        top_scores = torch.full((num_queries, codebook_top_k), -float("inf"), device=device)
        top_part_idx = torch.full((num_queries, codebook_top_k), -1, dtype=torch.long, device=device)
        top_row_idx = torch.full((num_queries, codebook_top_k), -1, dtype=torch.long, device=device)
        i = 0
        batch_count = 0

    total_batches = (len(partition_dirs) + partitions_per_batch - 1) // partitions_per_batch
    start_time = time.time()

    def save_checkpoint() -> None:
        tmp_path = ckpt_file.with_suffix(".tmp")
        torch.save(
            {
                "partition_names": partition_names,
                "codebook_top_k": codebook_top_k,
                "num_queries": num_queries,
                "codebook_fingerprint": cb_fingerprint,
                "top_scores": top_scores.cpu(),
                "top_part_idx": top_part_idx.cpu(),
                "top_row_idx": top_row_idx.cpu(),
                "next_i": i,
                "batch_count": batch_count,
            },
            tmp_path,
        )
        tmp_path.replace(ckpt_file)

    while i < len(partition_dirs):
        batch_local_ids = list(range(i, min(i + partitions_per_batch, len(partition_dirs))))
        i += partitions_per_batch
        batch_count += 1

        cent_list = []
        offsets = []
        offset = 0

        for local_id in batch_local_ids:
            cb = np.load(partition_dirs[local_id] / "codebook.npz")["vectors"]
            if cb.ndim == 1:
                cb = cb[np.newaxis, :]
            cent_list.append(cb)
            offsets.append((local_id, offset, offset + len(cb)))
            offset += len(cb)

        if not cent_list:
            continue

        cent_batch = torch.from_numpy(np.vstack(cent_list)).to(device=device, dtype=torch.float32)
        part_id = torch.empty(offset, dtype=torch.long, device=device)
        row_id = torch.empty(offset, dtype=torch.long, device=device)

        for local_id, start, end in offsets:
            part_id[start:end] = local_id
            row_id[start:end] = torch.arange(end - start, device=device)

        del cent_list

        for q_start in range(0, num_queries, query_batch_size):
            q_end = min(q_start + query_batch_size, num_queries)
            sims = torch.matmul(q_vecs[q_start:q_end], cent_batch.T)

            new_scores, new_part, new_row = update_running_topk(
                top_scores[q_start:q_end],
                top_part_idx[q_start:q_end],
                top_row_idx[q_start:q_end],
                sims,
                part_id,
                row_id,
                codebook_top_k,
            )
            top_scores[q_start:q_end] = new_scores
            top_part_idx[q_start:q_end] = new_part
            top_row_idx[q_start:q_end] = new_row

        del cent_batch
        del part_id
        del row_id

        if checkpoint_every_batches > 0 and batch_count % checkpoint_every_batches == 0:
            save_checkpoint()
            trim_host_memory()

        if batch_count % 500 == 0 or batch_count == total_batches:
            elapsed = time.time() - start_time
            rate = batch_count / elapsed if elapsed > 0 else 0
            print(f"[codebook-gpu:{gpu_id}] Batch {batch_count}/{total_batches} | Rate: {rate:.2f} b/s", flush=True)

    if ckpt_file.exists():
        ckpt_file.unlink()

    top_scores_cpu = top_scores.cpu()
    top_part_idx_cpu = top_part_idx.cpu()
    top_row_idx_cpu = top_row_idx.cpu()

    tmp_final = final_file.with_suffix(".tmp")
    torch.save(
        {
            "partition_names": partition_names,
            "codebook_top_k": codebook_top_k,
            "num_queries": num_queries,
            "codebook_fingerprint": cb_fingerprint,
            "top_scores": top_scores_cpu,
            "top_part_idx": top_part_idx_cpu,
            "top_row_idx": top_row_idx_cpu,
        },
        tmp_final,
    )
    tmp_final.replace(final_file)

    result_queue.put({
        "rank": rank,
        "partition_names": partition_names,
        "top_scores": top_scores_cpu.numpy(),
        "top_part_idx": top_part_idx_cpu.numpy(),
        "top_row_idx": top_row_idx_cpu.numpy(),
    })


# ==========================================================================
# INVERSION
# ==========================================================================

def build_routing_table(
    centroid_names: np.ndarray,
    centroid_rows: np.ndarray,
    codebook_top_k: int,
) -> dict[str, dict[int, list[int]]]:
    routing: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    num_queries = centroid_names.shape[0]

    for q_idx in range(num_queries):
        for ki in range(codebook_top_k):
            pname = centroid_names[q_idx, ki]
            cluster_id = int(centroid_rows[q_idx, ki])

            if pname == "" or cluster_id < 0:
                continue

            routing[pname][cluster_id].append(q_idx)

    return routing


# ==========================================================================
# PHASE 2
# ==========================================================================

def doc_worker(
    rank: int,
    gpu_id: int,
    assigned_partition_names: list[str],
    stage_a_dir: str,
    recovery_dir: str | None,
    index_dir: str,
    routing_for_assigned: dict[str, dict[int, list[int]]],
    query_vectors_np: np.ndarray,
    top_k: int,
    query_batch_size: int,
    result_queue: mp.Queue,
    cache_dir: Path,
    checkpoint_every_partitions: int,
) -> None:

    device = torch.device(f"cuda:{gpu_id}")
    q_vecs = torch.from_numpy(query_vectors_np).to(device=device, dtype=torch.float32)
    num_queries = q_vecs.shape[0]

    partition_names = list(assigned_partition_names)
    stage_a_root = Path(stage_a_dir)
    recovery_root = Path(recovery_dir) if recovery_dir else None
    index_root = Path(index_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = cache_dir / f"doc_scan_rank_{rank}.pt"
    final_file = cache_dir / f"doc_scan_final_rank_{rank}.pt"

    routing_hash = routing_fingerprint(routing_for_assigned)

    def _matches_current_run(payload: dict) -> bool:
        return (
            payload.get("partition_names") == partition_names
            and payload.get("top_k") == top_k
            and payload.get("num_queries") == num_queries
            and payload.get("routing_fingerprint") == routing_hash
        )

    if final_file.exists():
        final = torch.load(final_file, map_location=device)
        if _matches_current_run(final):
            print(f"[doc-gpu:{gpu_id}] Loaded fully-completed scoring pass from {final_file}.", flush=True)
            result_queue.put({
                "rank": rank,
                "partition_names": partition_names,
                "top_scores": final["top_scores"].cpu().numpy(),
                "top_part_idx": final["top_part_idx"].cpu().numpy(),
                "top_row_idx": final["top_row_idx"].cpu().numpy(),
            })
            return

    resumed = False
    if ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=device)
        if _matches_current_run(ckpt):
            top_scores = ckpt["top_scores"].to(device)
            top_part_idx = ckpt["top_part_idx"].to(device)
            top_row_idx = ckpt["top_row_idx"].to(device)
            next_local_id = ckpt["next_local_id"]
            resumed = True
            print(f"[doc-gpu:{gpu_id}] Resumed scoring pass from partition {next_local_id}.", flush=True)

    if not resumed:
        top_scores = torch.full((num_queries, top_k), -float("inf"), device=device)
        top_part_idx = torch.full((num_queries, top_k), -1, dtype=torch.long, device=device)
        top_row_idx = torch.full((num_queries, top_k), -1, dtype=torch.long, device=device)
        next_local_id = 0

    start_time = time.time()

    def save_checkpoint(local_id: int) -> None:
        tmp_path = ckpt_file.with_suffix(".tmp")
        torch.save(
            {
                "partition_names": partition_names,
                "top_k": top_k,
                "num_queries": num_queries,
                "routing_fingerprint": routing_hash,
                "top_scores": top_scores.cpu(),
                "top_part_idx": top_part_idx.cpu(),
                "top_row_idx": top_row_idx.cpu(),
                "next_local_id": local_id,
            },
            tmp_path,
        )
        tmp_path.replace(ckpt_file)

    for local_id in range(next_local_id, len(partition_names)):
        pname = partition_names[local_id]
        cluster_routing = routing_for_assigned[pname]

        # Load partition vectors (concatenating recovery if present)
        vectors, _, _ = load_partition_with_recovery(stage_a_root, recovery_root, pname)

        # Load mapping cluster_ids
        mapping_path = index_root / pname / "mapping.parquet"
        cluster_ids = pd.read_parquet(mapping_path, columns=["cluster_id"])["cluster_id"].to_numpy()

        # vectors and mapping.parquet must describe the exact same rows in
        # the exact same order: 04b_build_codebooks.py's read_stage_a_output
        # merges Stage A + recovery vectors this same way (Stage A rows
        # first, then recovery rows in their own file order) before
        # building codebook.npz/mapping.parquet, so a correctly up-to-date
        # partition always has len(vectors) == len(cluster_ids) exactly.
        # A mismatch means this partition's recovery directory has data
        # that mapping.parquet doesn't know about yet (Stage B ran before
        # recovery finished, or recovery changed since Stage B last built
        # it) - silently inventing cluster_id=0 for the extra rows would
        # make those rows nearly undiscoverable (Phase 1 only ever routes
        # queries to a cluster by real centroid similarity), so this must
        # be treated as a hard, fixable error, not tolerated.
        if len(vectors) != len(cluster_ids):
            raise RuntimeError(
                f"{pname}: vector count ({len(vectors)}, from Stage A + recovery) does not "
                f"match mapping.parquet's row count ({len(cluster_ids)}). This partition's "
                f"codebook is stale relative to its recovery directory - rerun "
                f"04b_build_codebooks.py with --recovery-dir for this partition before "
                f"retrieval can use it correctly."
            )

        for cluster_id, query_idxs in cluster_routing.items():
            doc_mask = (cluster_ids == cluster_id)
            row_idx_local = np.flatnonzero(doc_mask)

            if len(row_idx_local) == 0:
                continue

            vecs_c = torch.from_numpy(vectors[doc_mask]).to(device=device, dtype=torch.float32)
            part_id_c = torch.full((len(row_idx_local),), local_id, dtype=torch.long, device=device)
            row_id_c = torch.from_numpy(row_idx_local).to(device=device, dtype=torch.long)

            q_idx_arr = np.asarray(query_idxs, dtype=np.int64)

            for q_start in range(0, len(q_idx_arr), query_batch_size):
                q_idx_np = q_idx_arr[q_start: q_start + query_batch_size]
                q_chunk = torch.from_numpy(q_idx_np).to(device=device, dtype=torch.long)
                sims = torch.matmul(q_vecs[q_chunk], vecs_c.T)

                new_scores, new_part, new_row = update_running_topk(
                    top_scores[q_chunk],
                    top_part_idx[q_chunk],
                    top_row_idx[q_chunk],
                    sims,
                    part_id_c,
                    row_id_c,
                    top_k,
                )

                top_scores[q_chunk] = new_scores
                top_part_idx[q_chunk] = new_part
                top_row_idx[q_chunk] = new_row

                del q_chunk
                del sims

            del vecs_c
            del part_id_c
            del row_id_c

        del vectors
        del cluster_ids

        if checkpoint_every_partitions > 0 and (local_id + 1) % checkpoint_every_partitions == 0:
            save_checkpoint(local_id + 1)
            trim_host_memory()

        if (local_id + 1) % 500 == 0 or (local_id + 1) == len(partition_names):
            elapsed = time.time() - start_time
            rate = (local_id + 1) / elapsed if elapsed > 0 else 0
            print(f"[doc-gpu:{gpu_id}] Partition {local_id + 1}/{len(partition_names)} | Rate: {rate:.2f} p/s", flush=True)

    if ckpt_file.exists():
        ckpt_file.unlink()

    top_scores_cpu = top_scores.cpu()
    top_part_idx_cpu = top_part_idx.cpu()
    top_row_idx_cpu = top_row_idx.cpu()

    tmp_final = final_file.with_suffix(".tmp")
    torch.save(
        {
            "partition_names": partition_names,
            "top_k": top_k,
            "num_queries": num_queries,
            "routing_fingerprint": routing_hash,
            "top_scores": top_scores_cpu,
            "top_part_idx": top_part_idx_cpu,
            "top_row_idx": top_row_idx_cpu,
        },
        tmp_final,
    )
    tmp_final.replace(final_file)

    result_queue.put({
        "rank": rank,
        "partition_names": partition_names,
        "top_scores": top_scores_cpu.numpy(),
        "top_part_idx": top_part_idx_cpu.numpy(),
        "top_row_idx": top_row_idx_cpu.numpy(),
    })


# ==========================================================================
# Main
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(description="Two-phase hierarchical (IVF-style) multi-GPU semantic retrieval.")
    parser.add_argument("--representations-dir", default="05_tracing/outputs/semantic_representations")
    parser.add_argument("--index-dir", default="04_semantic_index/outputs")
    parser.add_argument("--stage-a-dir", required=True)
    parser.add_argument("--recovery-dir", default=None, help="Directory containing recovery_embeddings.npz per partition.")
    parser.add_argument("--output-file", default="05_alt_tracing/outputs/semantic_codebook_topk_matches.jsonl")
    parser.add_argument("--output-shards", type=int, default=1)
    parser.add_argument("--match-vectors-output-file", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--codebook-top-k", type=int, default=3)
    parser.add_argument("--query-batch-size", type=int, default=2048)
    parser.add_argument("--codebook-partitions-per-batch", type=int, default=64)
    parser.add_argument("--device", action="append")
    parser.add_argument("--cache-dir", default="05_alt_tracing/outputs/cache")
    parser.add_argument("--metadata-reader-workers", type=int, default=8)
    parser.add_argument("--checkpoint-every-batches", type=int, default=100)

    args = parser.parse_args()

    started = time.perf_counter()

    devices = []
    for raw in args.device or []:
        for item in raw.split(","):
            if item.strip().isdigit():
                devices.append(int(item.strip()))
    if not devices:
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []

    if not devices:
        raise SystemExit("No GPU devices available for execution.")

    print(f"[sem_trace_codebook] Utilizing GPUs: {devices}")

    reps_dir = Path(args.representations_dir).resolve()
    npz_path = reps_dir / "sentence_embeddings.npz"
    npy_path = reps_dir / "query_vectors.npy"
    sent_path = reps_dir / "sentences.jsonl"
    legacy_sent_path = reps_dir / "query_sentences.jsonl"

    if npz_path.exists():
        with np.load(npz_path) as data:
            q_vecs_np = data["vectors"].astype(np.float32)
    elif npy_path.exists():
        q_vecs_np = np.load(npy_path).astype(np.float32)
    else:
        raise SystemExit(f"No query vectors found in {reps_dir}.")

    total_queries = q_vecs_np.shape[0]

    query_sent_path = sent_path if sent_path.exists() else legacy_sent_path
    if not query_sent_path.exists():
        raise SystemExit(f"No query sentences found in {reps_dir}.")

    query_records = []
    with query_sent_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                query_records.append(json.loads(line))

    index_dir = Path(args.index_dir).resolve()
    stage_a_dir = Path(args.stage_a_dir).resolve()
    recovery_dir = Path(args.recovery_dir).resolve() if args.recovery_dir else None

    partition_dirs = discover_partition_dirs(index_dir)
    cache_dir = Path(args.cache_dir).resolve()

    mp.set_start_method("spawn", force=True)

    # ------------------ Phase 1 ------------------
    cb_result_queue: mp.Queue = mp.Queue()
    cb_processes = []

    for rank, gpu_id in enumerate(devices):
        assigned = assign_partitions(partition_dirs, rank, len(devices))
        p = mp.Process(
            target=codebook_worker,
            args=(
                rank, gpu_id, [str(d) for d in assigned], q_vecs_np, args.codebook_top_k,
                args.query_batch_size, args.codebook_partitions_per_batch, cb_result_queue,
                cache_dir, args.checkpoint_every_batches,
            ),
        )
        p.start()
        cb_processes.append(p)

    cb_worker_results = [cb_result_queue.get() for _ in cb_processes]
    for p in cb_processes:
        p.join()

    cb_worker_results.sort(key=lambda wr: wr["rank"])
    (centroid_scores, centroid_names, centroid_rows) = merge_worker_topk(cb_worker_results, args.codebook_top_k)

    # ------------------ Inversion ------------------
    routing = build_routing_table(centroid_names, centroid_rows, args.codebook_top_k)
    selected_names = sorted(routing.keys())

    # Fetch top candidate depth for deduplication
    search_top_k = args.top_k * 5

    # ------------------ Phase 2 ------------------
    doc_result_queue: mp.Queue = mp.Queue()
    doc_processes = []

    for rank, gpu_id in enumerate(devices):
        assigned_names = assign_partitions(selected_names, rank, len(devices))
        routing_for_assigned = {
            pname: {cid: list(qidxs) for cid, qidxs in routing[pname].items()}
            for pname in assigned_names
        }
        p = mp.Process(
            target=doc_worker,
            args=(
                rank, gpu_id, assigned_names, str(stage_a_dir), str(recovery_dir) if recovery_dir else None,
                str(index_dir), routing_for_assigned, q_vecs_np, search_top_k,
                args.query_batch_size, doc_result_queue, cache_dir, args.checkpoint_every_batches,
            ),
        )
        p.start()
        doc_processes.append(p)

    doc_worker_results = [doc_result_queue.get() for _ in doc_processes]
    for p in doc_processes:
        p.join()

    doc_worker_results.sort(key=lambda wr: wr["rank"])
    (final_scores, final_names, final_rows) = merge_worker_topk(doc_worker_results, search_top_k)

        # ------------------ Metadata resolution / output ------------------
    # Deliberately not done here. Phase 1 + Phase 2 have both written
    # their fully-completed cache files into cache_dir:
    #   codebook_routing_final_rank_*.pt
    #   doc_scan_final_rank_*.pt
    # finish_sem_trace_codebook.py reads those same files and does the
    # metadata resolution + output writing. Splitting at this exact point
    # lets the GPU job stop as soon as the last GPU forward pass is done,
    # instead of holding a GPU allocation while a ProcessPoolExecutor
    # chews through parquet reads on the CPU.
    print(
        f"[sem_trace_codebook] Phase 1 + Phase 2 complete in "
        f"{round(time.perf_counter() - started, 2)}s. "
        f"Cache written to {cache_dir}. Run finish_sem_trace_codebook.py "
        f"to resolve metadata and write output.",
        flush=True,
    )


if __name__ == "__main__":
    main()