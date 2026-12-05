#!/usr/bin/env python
"""Cluster precomputed sentence embeddings into codebook vectors."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from olmo2ir.pipeline_utils import write_json, write_jsonl


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def cluster_cosine_stats(
    input_vectors: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
) -> tuple[list[dict[str, float | int]], dict[str, float | int | None]]:
    normalized_inputs = normalize_vectors(input_vectors)
    normalized_centers = normalize_vectors(centers)
    cluster_rows: list[dict[str, float | int]] = []
    all_similarities: list[np.ndarray] = []

    for cluster_id in range(len(normalized_centers)):
        member_mask = labels == cluster_id
        member_vectors = normalized_inputs[member_mask]
        member_count = int(member_vectors.shape[0])
        if member_count == 0:
            cluster_rows.append(
                {
                    "cluster_id": cluster_id,
                    "member_count": 0,
                    "mean_cosine_to_centroid": 0.0,
                    "min_cosine_to_centroid": 0.0,
                    "p10_cosine_to_centroid": 0.0,
                    "median_cosine_to_centroid": 0.0,
                }
            )
            continue

        similarities = member_vectors @ normalized_centers[cluster_id]
        all_similarities.append(similarities)
        cluster_rows.append(
            {
                "cluster_id": cluster_id,
                "member_count": member_count,
                "mean_cosine_to_centroid": float(np.mean(similarities)),
                "min_cosine_to_centroid": float(np.min(similarities)),
                "p10_cosine_to_centroid": float(np.percentile(similarities, 10)),
                "median_cosine_to_centroid": float(np.median(similarities)),
            }
        )

    concatenated = np.concatenate(all_similarities) if all_similarities else np.array([], dtype=np.float32)
    nonempty_rows = [row for row in cluster_rows if int(row["member_count"]) > 0]
    summary: dict[str, float | int | None] = {
        "nonempty_cluster_count": len(nonempty_rows),
        "empty_cluster_count": len(cluster_rows) - len(nonempty_rows),
        "mean_cosine_to_centroid": float(np.mean(concatenated)) if len(concatenated) else None,
        "min_cosine_to_centroid": float(np.min(concatenated)) if len(concatenated) else None,
        "p10_cosine_to_centroid": float(np.percentile(concatenated, 10)) if len(concatenated) else None,
        "median_cosine_to_centroid": float(np.median(concatenated)) if len(concatenated) else None,
        "worst_cluster_mean_cosine": min(
            (float(row["mean_cosine_to_centroid"]) for row in nonempty_rows),
            default=None,
        ),
        "worst_cluster_p10_cosine": min(
            (float(row["p10_cosine_to_centroid"]) for row in nonempty_rows),
            default=None,
        ),
    }
    return cluster_rows, summary


def fit_minibatch_kmeans(
    vectors: np.ndarray,
    cluster_count: int,
    batch_size: int,
    max_iter: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    from sklearn.cluster import MiniBatchKMeans

    kmeans = MiniBatchKMeans(
        n_clusters=cluster_count,
        batch_size=batch_size,
        max_iter=max_iter,
        n_init="auto",
        random_state=random_state,
    )
    kmeans.fit(vectors)
    return kmeans.cluster_centers_.astype(np.float32), kmeans.labels_.astype(np.int32), float(kmeans.inertia_)


def cluster_quality_value(row: dict[str, float | int], quality_stat: str) -> float:
    field_by_stat = {
        "mean": "mean_cosine_to_centroid",
        "min": "min_cosine_to_centroid",
        "p10": "p10_cosine_to_centroid",
        "median": "median_cosine_to_centroid",
    }
    return float(row[field_by_stat[quality_stat]])


def auto_tune_codebook(
    input_vectors: np.ndarray,
    max_clusters: int,
    initial_clusters: int,
    target_cosine: float,
    quality_stat: str,
    batch_size: int,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str | None]]:
    if initial_clusters < 1:
        raise SystemExit("--initial-codebook-size must be positive.")
    if initial_clusters > max_clusters:
        raise SystemExit("--initial-codebook-size must be <= --codebook-size.")
    if initial_clusters >= len(input_vectors):
        labels = np.arange(len(input_vectors), dtype=np.int32)
        return input_vectors, labels, {
            "stop_reason": "input_vector_count_at_or_below_initial_clusters",
            "target_cluster_cosine": target_cosine,
            "cluster_quality_stat": quality_stat,
            "initial_cluster_count": int(len(input_vectors)),
            "max_cluster_count": max_clusters,
        }

    if initial_clusters == 1:
        centers = np.mean(input_vectors, axis=0, keepdims=True).astype(np.float32)
        labels = np.zeros(len(input_vectors), dtype=np.int32)
        inertia = None
    else:
        centers, labels, inertia = fit_minibatch_kmeans(
            input_vectors,
            initial_clusters,
            batch_size,
            max_iter,
            random_state=0,
        )

    split_count = 0
    stop_reason = "target_reached"
    final_worst_score: float | None = None
    while True:
        cluster_rows, _ = cluster_cosine_stats(input_vectors, centers, labels)
        nonempty_rows = [row for row in cluster_rows if int(row["member_count"]) > 0]
        worst_row = min(nonempty_rows, key=lambda row: cluster_quality_value(row, quality_stat))
        final_worst_score = cluster_quality_value(worst_row, quality_stat)
        if final_worst_score >= target_cosine:
            stop_reason = "target_reached"
            break
        if len(centers) >= max_clusters:
            stop_reason = "max_codebook_size_reached"
            break
        if int(worst_row["member_count"]) < 2:
            stop_reason = "worst_cluster_cannot_split"
            break

        cluster_id = int(worst_row["cluster_id"])
        member_indexes = np.flatnonzero(labels == cluster_id)
        subcenters, sublabels, _ = fit_minibatch_kmeans(
            input_vectors[member_indexes],
            2,
            batch_size,
            max_iter,
            random_state=split_count + 1,
        )
        if len(set(int(label) for label in sublabels)) < 2:
            stop_reason = "worst_cluster_split_collapsed"
            break

        new_cluster_id = len(centers)
        centers[cluster_id] = subcenters[0]
        centers = np.vstack([centers, subcenters[1]])
        labels[member_indexes[sublabels == 0]] = cluster_id
        labels[member_indexes[sublabels == 1]] = new_cluster_id
        split_count += 1

    return centers.astype(np.float32), labels, {
        "stop_reason": stop_reason,
        "target_cluster_cosine": target_cosine,
        "cluster_quality_stat": quality_stat,
        "initial_cluster_count": initial_clusters,
        "max_cluster_count": max_clusters,
        "split_count": split_count,
        "final_worst_cluster_score": final_worst_score,
        "initial_inertia": inertia,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster sentence embeddings into codebook vectors.")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "02_vocabulary" / "outputs" / "codebook"))
    parser.add_argument("--sentence-embeddings", required=True, help="Precomputed sentence_embeddings.npz from create_sentence_embeddings.py.")
    parser.add_argument("--codebook-size", type=int, default=512, help="Maximum number of auto-tuned codebook centroids to keep.")
    parser.add_argument("--kmeans-batch-size", type=int, default=2048)
    parser.add_argument("--kmeans-iterations", type=int, default=100, help="Maximum MiniBatchKMeans iterations for each local split.")
    parser.add_argument("--threads", type=int, help="Thread count for sklearn/OpenMP-backed k-means.")
    parser.add_argument("--initial-codebook-size", type=int, default=1, help="Starting k for auto-tuning.")
    parser.add_argument("--target-cluster-cosine", type=float, default=0.8, help="Cosine cohesion target for auto-tuning.")
    parser.add_argument(
        "--cluster-quality-stat",
        choices=("min", "p10", "mean", "median"),
        default="p10",
        help="Per-cluster cosine statistic used for auto-tuning.",
    )
    args = parser.parse_args()

    codebook_size = args.codebook_size
    if codebook_size < 1:
        raise SystemExit("--codebook-size must be positive.")
    if args.threads is not None:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = str(args.threads)

    started_at = time.time()
    embedding_path = Path(args.sentence_embeddings).expanduser().resolve()
    input_vectors = np.load(embedding_path, allow_pickle=False)["vectors"].astype(np.float32)
    manifest = json.loads((embedding_path.parent / "manifest.json").read_text(encoding="utf-8"))
    vector_model = str(manifest["vector_model"])
    input_files = [str(path) for path in manifest["input_files"]]
    input_vector_count = int(input_vectors.shape[0])

    vectors, labels, auto_tune_summary = auto_tune_codebook(
        input_vectors,
        max_clusters=codebook_size,
        initial_clusters=args.initial_codebook_size,
        target_cosine=args.target_cluster_cosine,
        quality_stat=args.cluster_quality_stat,
        batch_size=args.kmeans_batch_size,
        max_iter=args.kmeans_iterations,
    )
    clustering_method = "bisecting_minibatch_kmeans"
    clusters = int(vectors.shape[0])
    vectors = normalize_vectors(vectors)

    cluster_rows, cosine_summary = cluster_cosine_stats(input_vectors, vectors, labels)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "codebook_vectors.npz", vectors=vectors)
    write_jsonl(output_dir / "cluster_quality.jsonl", cluster_rows)
    write_json(
        output_dir / "manifest.json",
        {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.time() - started_at, 3),
            "input_files": input_files,
            "sentence_embeddings": str(embedding_path),
            "input_vector_count": input_vector_count,
            "max_codebook_size": codebook_size,
            "clustering_method": clustering_method,
            "auto_tune": auto_tune_summary,
            "cluster_count": clusters,
            "cluster_cosine_summary": cosine_summary,
            "threads": args.threads,
            "vector_count": int(vectors.shape[0]),
            "vector_dim": int(vectors.shape[1]),
            "vector_model": vector_model,
        },
    )
    print(f"Wrote {int(vectors.shape[0])} codebook vectors from {input_vector_count} input vectors to {output_dir}")


if __name__ == "__main__":
    main()
