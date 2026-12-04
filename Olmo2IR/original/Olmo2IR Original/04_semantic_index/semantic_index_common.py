#!/usr/bin/env python
"""
Shared utilities for the two-stage semantic indexing pipeline:

  Stage A (04a_compute_embeddings.py, runs on Alpha/GPU):
      raw text partitions -> tokenize -> GPU forward pass -> embeddings.npz

  Stage B (04b_build_codebooks.py, runs on Romeo/CPU):
      embeddings.npz -> FAISS bisecting k-means codebook tuning ->
      codebook.npz + mapping.parquet + manifest.json

Both stages are independently checkpointed against files on the same
shared filesystem (quokka, mounted on both Alpha and Romeo) -- stage B
does not need to wait for stage A to fully finish; it just processes
whatever embeddings.npz files already exist and can be re-run
incrementally as stage A produces more.

Everything in this module is pure CPU / pure numpy+FAISS -- nothing here
touches a GPU or a tokenizer, which is exactly why it was safe to extract
unchanged from the original combined script.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import faiss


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
    out of the forward pass normalized), so spherical=True makes the
    objective FAISS optimizes (squared Euclidean distance between
    normalized vectors) directly consistent with the cosine-similarity
    quality stat this module tunes against."""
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
    # recomputing stats for all clusters on every iteration.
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

class StageCheckpointManager:
    """Same design as the combined script's EmbeddingsCheckpointManager,
    generalized with a `stage` tag in the filename so stage A and stage B
    checkpoints never collide even though they may share an output-tree
    ancestor directory. Each node/task only ever WRITES its own file;
    reads union every checkpoint file for this stage across all node ids,
    so changing --num-nodes between runs (or between stage A and B, which
    may use entirely different node counts) never causes work to be
    silently redone or silently skipped incorrectly."""

    def __init__(self, output_dir: Path, stage: str, node_id: int = 0):
        self.output_dir = output_dir
        self.stage = stage
        self.ckpt_path = output_dir / f"checkpoint_{stage}_node_{node_id:03d}.json"
        self.completed_partitions: set[str] = set()
        self._load_all()

    def _load_all(self):
        for ckpt_file in sorted(self.output_dir.glob(f"checkpoint_{self.stage}_node_*.json")):
            try:
                with open(ckpt_file, "r", encoding="utf-8") as f:
                    self.completed_partitions.update(json.load(f))
            except (json.JSONDecodeError, OSError) as e:
                print(f"[{self.stage}] WARNING: could not read {ckpt_file} ({e}); skipping it for resume purposes.", flush=True)

    def mark_completed(self, partition_key: str):
        self.completed_partitions.add(partition_key)
        tmp_ckpt = self.ckpt_path.with_suffix(".tmp")
        with open(tmp_ckpt, "w", encoding="utf-8") as f:
            json.dump(list(self.completed_partitions), f)
        tmp_ckpt.replace(self.ckpt_path)


def assign_partitions(all_partitions: list[str], node_id: int, num_nodes: int) -> list[str]:
    """
    Deterministically split partitions across nodes by content hash, not
    list position.

    The previous implementation, `all_partitions[node_id::num_nodes]`,
    depends on where each item falls in a freshly re-scanned, freshly
    re-sorted list. Every caller of this function globs its own input
    directory fresh on every run, and in every one of these pipelines an
    *upstream* stage can still be adding to that directory between runs
    (Stage B reads Stage A's output while Stage A may still be running;
    the recovery embed stage reads the recovery tokenize stage's output
    the same way). So the total item count - and therefore every item's
    index - can differ between two runs of the same job, even when
    almost all the same partitions are present both times.

    Round-robin slicing (`[node_id::num_nodes]`) is the worst case for
    this: inserting even a handful of new items anywhere before a given
    position shifts that item's `index % num_nodes` bucket, which can
    reassign nearly the entire list to different nodes between runs. A
    hash of each partition's own path string doesn't depend on how many
    other partitions exist or in what order they were discovered - a
    given partition always lands on the same node_id, run after run,
    regardless of what else has shown up in the meantime.

    This changes *which* node a given partition is assigned to compared
    to the old scheme, but not correctness: every caller checks actual
    completion (a checkpoint-file set union in Stage A/B via
    StageCheckpointManager, an output-file existence check in the
    recovery tokenize/embed scripts) before (re)doing anything, so a
    partition landing on a different node_id than before never causes
    lost or duplicated output - it only avoids the instability that made
    a node's remaining workload look wildly different between runs.

    Uses sha256 rather than Python's built-in hash(): str hashing is
    randomized per-process via PYTHONHASHSEED unless explicitly disabled,
    which would make hash() exactly as unstable across separate job
    submissions as the old index-based scheme was.
    """
    if num_nodes <= 1:
        return list(all_partitions)

    def bucket(item: str) -> int:
        digest = hashlib.sha256(item.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % num_nodes

    return [p for p in all_partitions if bucket(p) == node_id]


class PartitionAccumulator:
    """Tracks a single partition's shard-encode results as they complete,
    which can happen in any order once shards are submitted without a
    per-partition join. Not shared across threads -- only ever touched
    from a single dispatcher loop, so no locking needed."""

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