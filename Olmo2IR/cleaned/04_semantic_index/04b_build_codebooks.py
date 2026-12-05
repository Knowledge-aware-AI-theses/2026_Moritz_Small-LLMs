#!/usr/bin/env python
"""
Stage B of the two-stage semantic indexing pipeline (runs on Romeo/CPU).

Pipeline: embeddings.npz (from Stage A, vectors + doc_ids only) + the
original raw-text parquet -> FAISS bisecting-kmeans codebook auto-tuning
-> codebook.npz + mapping.parquet + manifest.json.

Text is re-read from the original source parquet (via the relative path
recorded in each partition's manifest_stageA.json), not from
embeddings.npz. Stage A used to write a compressed copy of the text into
embeddings.npz too, but that competed with its own tokenizer threads for
CPU on Alpha; re-reading it here instead costs nothing worth worrying
about, since Romeo has cores to spare and no GPU-adjacent workload
contending for them. Pass --raw-text-dir pointing at whatever Stage A's
own --input-dir was.

Pure CPU, embarrassingly parallel across partitions -- no GPU, no
tokenizer. Romeo has 128 physical cores/node with SMT disabled by
default, so this is a natural fit for a large ProcessPoolExecutor of
single-threaded FAISS workers, with no competing GPU-adjacent workload to
budget around at all.

Reads directly from Stage A's output directory on the shared `quokka`
filesystem (mounted on both Alpha and Romeo) -- no data transfer step
needed. Can be run before Stage A fully finishes; it just processes
whatever embeddings.npz files exist at the time and is safe to re-run
incrementally as more appear (independent, separately-namespaced
checkpointing -- see semantic_index_common.StageCheckpointManager).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import queue
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import faiss
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_index_common import StageCheckpointManager, assign_partitions, auto_tune_codebook

DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"
STAGE = "stageB_codebook"


def init_codebook_worker(faiss_threads_per_worker: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(faiss_threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(faiss_threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(faiss_threads_per_worker)
    faiss.omp_set_num_threads(faiss_threads_per_worker)
    print(f"[stageB-worker] pid={os.getpid()} faiss_threads={faiss_threads_per_worker}", flush=True)


def recovery_status(recovery_dir: Path | None, part_stem: str) -> tuple[bool, int, float | None]:
    """
    Whether recovery output exists for a partition, how many recovery
    chunks it contains, and the recovery manifest's mtime - read purely
    from manifest_stageA_recovery.json's small metadata plus a stat()
    call, never touching the (possibly large) recovery_embeddings.npz
    itself just to answer this.

    Used both to decide whether to merge recovery vectors in when
    building a partition's codebook, and later to detect when a partition
    that was already built needs REbuilding because recovery data has
    since appeared or changed (see the staleness check in main()).

    The mtime matters because recovery data has genuinely been
    regenerated in place multiple times over this pipeline's life (bug
    fixes to the tokenizer/embedder, targeted repairs of specific broken
    partitions) - often with the SAME total chunk count as before, since
    fixing e.g. a special-token-handling bug or a corrupted npz doesn't
    usually change how many windows a document needs. Comparing only
    recovery_chunks would silently miss exactly that case: a partition
    whose recovery content changed after 04b already built its codebook
    from the old content would never be rebuilt, and load_partition_with_
    recovery() at query time would then read the NEW recovery data while
    mapping.parquet/documents.parquet/codebook.npz still describe the OLD
    data at the same row indices - a real, confidently-wrong misattribution
    (a real vector's similarity score, reported under the wrong document's
    doc_id/text), not a crash. The recovery-embed pipeline writes
    recovery_embeddings.npz first and manifest_stageA_recovery.json last,
    atomically (see 04aa_tokenize_rest.py/04aa_embed_rest.py), so the
    manifest's mtime is a reliable "as of exactly this moment" marker for
    the data it describes.
    """
    if recovery_dir is None:
        return False, 0, None

    manifest_path = recovery_dir / part_stem / "manifest_stageA_recovery.json"
    if not manifest_path.exists():
        return False, 0, None

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        mtime = manifest_path.stat().st_mtime
    except (json.JSONDecodeError, OSError):
        # An unreadable/mid-write recovery manifest shouldn't block Stage B
        # from building a codebook off Stage A alone - treat it the same
        # as "not available yet" rather than crashing.
        return False, 0, None

    return True, int(manifest.get("recovery_chunks", 0)), mtime


def read_stage_a_output(
    embeddings_npz_path: str,
    part_key: str,
    part_stem: str,
    raw_text_dir: str,
    recovery_dir: Path | None,
) -> dict:
    """CPU/disk-bound. Reads a single Stage A embeddings.npz (vectors,
    doc_ids only) plus the matching source parquet for text, located via
    the exact relative path Stage A recorded in manifest_stageA.json.

    Stage A contributes exactly one vector/document row per source row.
    The corresponding document texts are kept separately from the
    embedding-row metadata.

    If recovery data is available, its chunk vectors are appended as
    additional embedding rows. Recovery rows are matched to Stage A
    documents by doc_id, but their full document text is NOT duplicated
    in memory. The original Stage A document texts are returned separately
    and are written once to documents.parquet by Stage B.

    Thus:
      - document_doc_ids/document_texts: exactly one row per Stage A doc
      - vectors/doc_ids/chunk metadata: one row per embedding/chunk

    This avoids duplicating very large document strings once per recovery
    chunk. A long document with hundreds/thousands of recovery chunks is
    therefore represented by one text in documents.parquet rather than
    hundreds/thousands of copies in mapping.parquet.
    """
    manifest_path = Path(embeddings_npz_path).parent / "manifest_stageA.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        stage_a_manifest = json.load(f)

    raw_parquet_path = Path(raw_text_dir) / stage_a_manifest["partition"]

    with np.load(embeddings_npz_path, allow_pickle=True) as data:
        vectors = data["vectors"]
        doc_ids = data["doc_ids"].tolist()

    document_texts = pd.read_parquet(raw_parquet_path, columns=["text"])["text"].tolist()

    if len(document_texts) != len(doc_ids):
        raise RuntimeError(
            f"Row count mismatch for {part_key}: "
            f"{len(document_texts)} rows read from {raw_parquet_path} vs "
            f"{len(doc_ids)} doc_ids from {embeddings_npz_path}. "
            "The source parquet may have changed since Stage A ran."
        )

    n_docs = len(doc_ids)

    # These arrays describe one row per embedding. Stage A's original
    # document-level rows use chunk_id=0 and -1 span sentinels.
    chunk_ids = np.zeros(n_docs, dtype=np.int32)
    token_starts = np.full(n_docs, -1, dtype=np.int64)
    token_ends = np.full(n_docs, -1, dtype=np.int64)
    char_starts = np.full(n_docs, -1, dtype=np.int64)
    char_ends = np.full(n_docs, -1, dtype=np.int64)

    recovery_available, recovery_chunk_count, recovery_mtime = recovery_status(recovery_dir, part_stem)

    if recovery_available and recovery_chunk_count > 0:
        recovery_npz_path = recovery_dir / part_stem / "recovery_embeddings.npz"

        if not recovery_npz_path.exists():
            raise RuntimeError(
                f"Recovery manifest for {part_key} reports "
                f"{recovery_chunk_count} chunks, but "
                f"{recovery_npz_path} does not exist."
            )

        with np.load(recovery_npz_path, allow_pickle=True) as rdata:
            r_vectors = rdata["vectors"]
            r_doc_ids = rdata["doc_ids"].tolist()
            r_chunk_ids = rdata["chunk_ids"]
            r_token_starts = rdata["token_starts"]
            r_token_ends = rdata["token_ends"]

            r_char_starts = (
                rdata["char_starts"]
                if "char_starts" in rdata.files
                else np.full(len(r_doc_ids), -1, dtype=np.int64)
            )

            r_char_ends = (
                rdata["char_ends"]
                if "char_ends" in rdata.files
                else np.full(len(r_doc_ids), -1, dtype=np.int64)
            )

        if len(r_doc_ids) != recovery_chunk_count:
            raise RuntimeError(
                f"Recovery count mismatch for {part_key}: manifest reports "
                f"{recovery_chunk_count} chunks, but recovery_embeddings.npz "
                f"contains {len(r_doc_ids)} rows."
            )

        unknown_doc_ids = set(r_doc_ids) - set(doc_ids)
        if unknown_doc_ids:
            raise RuntimeError(
                f"Recovery data for {part_key} references "
                f"{len(unknown_doc_ids)} doc_id(s) not present in Stage A's "
                f"own doc_ids for this partition "
                f"(e.g. {next(iter(unknown_doc_ids))!r}). "
                "Recovery and Stage A output have diverged - do not merge blindly."
            )

        # IMPORTANT:
        # Do not append recovery texts here.
        #
        # Recovery rows only need their doc_id. Their document text is stored
        # once in document_texts above and will be written once to
        # documents.parquet. This is what prevents a long document with
        # hundreds/thousands of recovery chunks from creating hundreds/
        # thousands of copies of the same large string.
        vectors = np.vstack([vectors, r_vectors]).astype(np.float32, copy=False)

        doc_ids = doc_ids + r_doc_ids

        chunk_ids = np.concatenate([chunk_ids, r_chunk_ids.astype(np.int32, copy=False)])

        token_starts = np.concatenate([token_starts, r_token_starts.astype(np.int64, copy=False)])

        token_ends = np.concatenate([token_ends, r_token_ends.astype(np.int64, copy=False)])

        char_starts = np.concatenate([char_starts, r_char_starts.astype(np.int64, copy=False)])

        char_ends = np.concatenate([char_ends, r_char_ends.astype(np.int64, copy=False)])

    return {
        "part_key": part_key,
        "part_stem": part_stem,

        # Exactly one row per original Stage A document.
        "doc_count": n_docs,
        "document_doc_ids": doc_ids[:n_docs],
        "document_texts": document_texts,

        # One row per embedding, including recovery chunks.
        "recovery_chunk_count": (
            recovery_chunk_count if recovery_available else 0
        ),
        "recovery_mtime": recovery_mtime if recovery_available else None,
        "vectors": vectors,
        "doc_ids": doc_ids,
        "chunk_ids": chunk_ids,
        "token_starts": token_starts,
        "token_ends": token_ends,
        "char_starts": char_starts,
        "char_ends": char_ends,
    }


def build_codebook_partition(
    vectors: np.ndarray,
    doc_ids: list[str],
    document_doc_ids: list[str],
    document_texts: list[str],
    chunk_ids: np.ndarray,
    token_starts: np.ndarray,
    token_ends: np.ndarray,
    char_starts: np.ndarray,
    char_ends: np.ndarray,
    part_key: str,
    part_stem: str,
    doc_count: int,
    recovery_chunk_count: int,
    recovery_mtime: float | None,
    output_dir: Path,
    max_codebook_size: int,
    target_cosine: float,
    quality_stat: str,
) -> str:
    """CPU-bound (FAISS k-means) + disk-bound output generation.

    The output deliberately separates document text from embedding-row
    metadata:

      documents.parquet
          exactly one row per original Stage A document:
          doc_id, text

      mapping.parquet
          exactly one row per embedding/chunk:
          row_idx, doc_id, chunk/span metadata, cluster_id

    Recovery chunks therefore reference their parent document through
    doc_id instead of carrying another copy of the full document text.

    This is semantically equivalent to storing text on every mapping row,
    but avoids catastrophic string duplication for long documents with
    many recovery chunks.
    """
    codebook_vectors, cluster_labels, tune_summary = auto_tune_codebook(
        vectors,
        max_clusters=max_codebook_size,
        target_cosine=target_cosine,
        quality_stat=quality_stat,
    )

    part_out_dir = output_dir / part_stem
    part_out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        part_out_dir / "codebook.npz",
        vectors=codebook_vectors,
        labels=cluster_labels,
    )

    # ------------------------------------------------------------------
    # Document table: exactly one text copy per Stage A document.
    # ------------------------------------------------------------------
    if len(document_doc_ids) != len(document_texts):
        raise RuntimeError(
            f"Document metadata mismatch for {part_key}: "
            f"{len(document_doc_ids)} doc_ids vs "
            f"{len(document_texts)} texts."
        )

    if len(document_doc_ids) != doc_count:
        raise RuntimeError(
            f"Document count mismatch for {part_key}: expected "
            f"{doc_count}, got {len(document_doc_ids)}."
        )

    documents_df = pd.DataFrame({"doc_id": document_doc_ids, "text": document_texts})

    documents_df.to_parquet(part_out_dir / "documents.parquet", index=False)

    # ------------------------------------------------------------------
    # Mapping table: exactly one row per embedding.
    #
    # NO text column here.
    # ------------------------------------------------------------------
    if len(cluster_labels) != len(doc_ids):
        raise RuntimeError(
            f"Cluster-label count mismatch for {part_key}: "
            f"{len(cluster_labels)} labels vs {len(doc_ids)} embedding rows."
        )

    mapping_df = pd.DataFrame({
        "row_idx": np.arange(len(doc_ids), dtype=np.int64),
        "doc_id": doc_ids,
        "chunk_id": chunk_ids,
        "token_start": token_starts,
        "token_end": token_ends,
        "char_start": char_starts,
        "char_end": char_ends,
        "cluster_id": cluster_labels.astype(np.int64),
    })

    mapping_df.to_parquet(part_out_dir / "mapping.parquet", index=False)

    manifest = {
        "partition": part_key,
        "doc_count": doc_count,
        "recovery_chunk_count": recovery_chunk_count,
        "recovery_mtime": recovery_mtime,
        "total_rows": len(doc_ids),
        "embedding_dim": int(vectors.shape[1]),
        "codebook_clusters": int(codebook_vectors.shape[0]),
        "auto_tune_summary": tune_summary,
        "mapping_file": "mapping.parquet",
        "documents_file": "documents.parquet",
        "created_at": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(),
        ),
    }

    with open(part_out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[stageB] Built codebook: {part_key} "
        f"(docs={doc_count} recovery_chunks={recovery_chunk_count} "
        f"rows={len(doc_ids)})",
        flush=True,
    )

    return part_key


def main():
    parser = argparse.ArgumentParser(description="Stage B: build FAISS codebooks on CPU (Romeo).")
    parser.add_argument("--input-dir", required=True, help="Stage A's output dir (contains <part_stem>/embeddings.npz).")
    parser.add_argument(
        "--raw-text-dir",
        required=True,
        help="Stage A's own --input-dir (the raw-text parquet partitions it read from). Needed to "
        "re-read text, since embeddings.npz only holds vectors+doc_ids now. Must be reachable from "
        "wherever this script runs - e.g. the shared quokka mount, same as --input-dir.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to save codebook.npz/mapping.parquet per partition. Can be the same as --input-dir if you want everything colocated.")
    parser.add_argument(
        "--recovery-dir",
        default=None,
        help="04aa_embed_rest.py's --output-dir (recovery chunk embeddings for documents Stage A "
        "truncated). Optional - if omitted, codebooks are built from Stage A's whole-document "
        "vectors alone, same as before this option existed. If given, a partition whose recovery "
        "data doesn't exist yet is still built from Stage A alone (nothing to merge yet), but is "
        "automatically REbuilt on a later run once recovery output for it appears - see the "
        "staleness check in the pending-partition logic below.",
    )
    parser.add_argument("--max-codebook-size", type=int, default=2048)
    parser.add_argument("--target-cosine", type=float, default=0.8)
    parser.add_argument("--quality-stat", choices=("min", "p10", "mean", "median"), default="p10")
    parser.add_argument("--multiprocessing-start-method", default=DEFAULT_MULTIPROCESSING_START_METHOD)
    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--reader-workers", type=int, default=4, help="Threads reading embeddings.npz + the matching source parquet -- I/O bound, cheap to over-provision a little, especially with Romeo's core count.")
    parser.add_argument("--codebook-workers", type=int, default=120, help="Process pool size for FAISS codebook tuning. Romeo has 128 physical cores/node with SMT off by default -- leave a few cores for reader threads/OS overhead.")
    parser.add_argument("--faiss-threads-per-worker", type=int, default=1, help="Many single-threaded workers, not few multi-threaded ones -- matches the earlier finding on Alpha that this scales better for this workload.")
    parser.add_argument("--max-inflight", type=int, default=150, help="Read-ahead depth: how many partitions' embeddings can be resident in memory at once. Embeddings are much smaller than raw text was, so this can be set higher than the equivalent Stage A setting without concern.")
    args = parser.parse_args()

    if not (0 <= args.node_id < args.num_nodes):
        raise ValueError(f"--node-id ({args.node_id}) must be in [0, --num-nodes) = [0, {args.num_nodes})")

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    recovery_dir = Path(args.recovery_dir).resolve() if args.recovery_dir else None

    if recovery_dir is None:
        print(
            "[stageB] --recovery-dir not given - codebooks will be built from Stage A's "
            "whole-document vectors only. Documents Stage A truncated will only ever be "
            "matched by their (possibly incomplete) first-window vector.",
            flush=True,
        )

    ckpt_mgr = StageCheckpointManager(output_dir, STAGE, args.node_id)

    # Stage A writes <output_dir>/<part_stem>/embeddings.npz -- glob for
    # those specifically, using the part_stem directory name as the
    # partition key (Stage A's part_key -> part_stem mapping is
    # deterministic and reversible via manifest_stageA.json if ever
    # needed, but the directory name alone is a stable, unique key here).
    all_embeddings_files = sorted(str(p) for p in input_dir.glob("*/embeddings.npz"))
    my_files = assign_partitions(all_embeddings_files, args.node_id, args.num_nodes)

    def partition_key(p_path: str) -> str:
        # part_stem directory name, e.g. "worker_node014_w16__partition_00093"
        return Path(p_path).parent.name

    def needs_build(p_path: str) -> bool:
        part_stem = partition_key(p_path)

        if part_stem not in ckpt_mgr.completed_partitions:
            return True

        if recovery_dir is None:
            return False

        # Already built once - but was it built WITH whatever recovery
        # data exists right now? A partition built before its recovery
        # chunks were ready (or before --recovery-dir was even passed)
        # would otherwise stay checkpointed as "done" forever and never
        # pick up recovery data that shows up later. Compare against
        # this partition's own previously-written manifest.json rather
        # than assuming: a mismatch means recovery appeared/changed since
        # the last build and this partition needs to be redone.
        #
        # Comparing recovery_chunk_count alone is NOT enough: recovery
        # data has genuinely been regenerated in place multiple times
        # over this pipeline's life (tokenizer/embedder bug fixes,
        # targeted repairs of specific broken partitions), frequently
        # with the SAME total chunk count as before, since fixing e.g. a
        # special-token bug or a corrupted npz doesn't usually change how
        # many windows a document needs. A count-only check would then
        # silently treat that partition as already up to date and never
        # rebuild it - meaning mapping.parquet/documents.parquet/
        # codebook.npz keep describing the OLD recovery content at each
        # row index while load_partition_with_recovery() at query time
        # reads the NEW content. That produces a genuinely real vector
        # similarity score reported under the WRONG document's doc_id/
        # text - confidently wrong results, not a crash, and exactly the
        # "unrelated matches despite reading the whole document" failure
        # mode this was built to catch. recovery_mtime, recorded from the
        # recovery manifest at build time, catches a content change even
        # when the count happens to stay identical.
        built_manifest_path = output_dir / part_stem / "manifest.json"
        try:
            with open(built_manifest_path, "r", encoding="utf-8") as f:
                built_manifest = json.load(f)
            previously_built_count = int(built_manifest.get("recovery_chunk_count", 0))
            previously_built_mtime = built_manifest.get("recovery_mtime")
        except (OSError, json.JSONDecodeError):
            # Checkpointed as done but its manifest is missing/corrupt -
            # be safe and rebuild rather than trust a stale/unreadable record.
            return True

        _, current_recovery_count, current_recovery_mtime = recovery_status(recovery_dir, part_stem)

        if current_recovery_count != previously_built_count:
            return True

        return current_recovery_mtime != previously_built_mtime

    pending = [p for p in my_files if needs_build(p)]

    print(
        f"[stageB] [node {args.node_id}/{args.num_nodes}] "
        f"Total embeddings.npz found (all nodes): {len(all_embeddings_files)}, "
        f"Assigned to this node: {len(my_files)}, "
        f"Completed: {len(ckpt_mgr.completed_partitions)}, "
        f"Pending (new + needing a recovery-data rebuild): {len(pending)}"
    )

    if not pending:
        print(f"[stageB] [node {args.node_id}] All assigned partitions are processed (or Stage A hasn't produced any yet). Exiting.")
        return

    import multiprocessing as mp
    mp_context = mp.get_context(args.multiprocessing_start_method)

    codebook_pool = ProcessPoolExecutor(
        max_workers=args.codebook_workers,
        initializer=init_codebook_worker,
        initargs=(args.faiss_threads_per_worker,),
        mp_context=mp_context,
    )
    reader_pool = ThreadPoolExecutor(max_workers=args.reader_workers)

    # A worker OOM (e.g. from a pathologically long document) doesn't just
    # fail the one task it was running - it poisons the whole
    # ProcessPoolExecutor: every subsequent .submit() on it raises
    # BrokenProcessPool immediately, and every future already queued on it
    # surfaces the same error when awaited. Left unhandled, that kills this
    # entire array task and abandons every partition it hadn't gotten to
    # yet, even though the failure was specific to one partition. The fix
    # is to rebuild the pool on the first sign of this and keep going -
    # bounded, so a systemic OOM (not a one-off) still surfaces instead of
    # silently burning the whole walltime in a rebuild loop.
    MAX_POOL_RESTARTS = 3
    pool_restart_count = 0

    def rebuild_codebook_pool() -> None:
        nonlocal codebook_pool
        print(
            "[stageB] Rebuilding codebook worker pool after a failure "
            "(an OOM-killed worker leaves the pool unusable for any further submissions).",
            flush=True,
        )
        codebook_pool.shutdown(wait=False, cancel_futures=True)
        codebook_pool = ProcessPoolExecutor(
            max_workers=args.codebook_workers,
            initializer=init_codebook_worker,
            initargs=(args.faiss_threads_per_worker,),
            mp_context=mp_context,
        )

    def submit_codebook(*call_args):
        nonlocal pool_restart_count
        while True:
            try:
                return codebook_pool.submit(build_codebook_partition, *call_args)
            except BrokenProcessPool:
                if pool_restart_count >= MAX_POOL_RESTARTS:
                    raise RuntimeError(
                        f"codebook worker pool broke {pool_restart_count} times "
                        f"(max={MAX_POOL_RESTARTS}) - this looks like a systemic OOM, not a "
                        "one-off bad partition. Aborting this array task; already-checkpointed "
                        "partitions are safe, resubmit to continue with the rest."
                    )
                pool_restart_count += 1
                rebuild_codebook_pool()

    try:
        pending_idx = 0
        event_queue: "queue.Queue[tuple]" = queue.Queue()
        outstanding_count = 0

        def on_done(fut, kind, ctx):
            event_queue.put((kind, ctx, fut))

        def track(fut, kind, ctx) -> None:
            nonlocal outstanding_count
            outstanding_count += 1
            fut.add_done_callback(functools.partial(on_done, kind=kind, ctx=ctx))

        def admit_next_read() -> None:
            nonlocal pending_idx
            if pending_idx >= len(pending):
                return
            p_path = pending[pending_idx]
            pending_idx += 1
            part_key = partition_key(p_path)
            part_stem = part_key
            fut = reader_pool.submit(
                read_stage_a_output, p_path, part_key, part_stem, args.raw_text_dir, recovery_dir
            )
            track(fut, "read", (part_key,))

        READ_AHEAD = max(1, args.max_inflight)
        for _ in range(min(READ_AHEAD, len(pending))):
            admit_next_read()

        total_pending = len(pending)
        completed_count = 0

        while outstanding_count > 0:
            kind, ctx, fut = event_queue.get()
            outstanding_count -= 1

            if kind == "read":
                (part_key,) = ctx
                try:
                    result = fut.result()
                except Exception as exc:
                    print(
                        f"[stageB] skipping {part_key}: read failed "
                        f"({type(exc).__name__}: {exc}). Not checkpointed - will retry on the next run.",
                        flush=True,
                    )
                    admit_next_read()
                    continue

                cfut = submit_codebook(
                    result["vectors"],
                    result["doc_ids"],
                    result["document_doc_ids"],
                    result["document_texts"],
                    result["chunk_ids"],
                    result["token_starts"],
                    result["token_ends"],
                    result["char_starts"],
                    result["char_ends"],
                    result["part_key"],
                    result["part_stem"],
                    result["doc_count"],
                    result["recovery_chunk_count"],
                    result["recovery_mtime"],
                    output_dir,
                    args.max_codebook_size,
                    args.target_cosine,
                    args.quality_stat,
                )
                track(cfut, "codebook", (part_key,))
                # Same principle as Stage A: only admit the next read once
                # a partition is FULLY done (codebook branch below), not
                # when this read completes -- otherwise reading (fast)
                # would race arbitrarily far ahead of codebook building
                # (slow), unboundedly growing memory regardless of
                # --max-inflight. See Stage A's/the combined script's
                # history for the OOM this caused when done wrong.

            elif kind == "codebook":
                (part_key,) = ctx
                try:
                    completed_key = fut.result()
                except Exception as exc:
                    print(
                        f"[stageB] skipping {part_key}: codebook build failed "
                        f"({type(exc).__name__}: {exc}). Not checkpointed - will retry on the next run.",
                        flush=True,
                    )
                    admit_next_read()
                    continue

                ckpt_mgr.mark_completed(completed_key)
                completed_count += 1
                print(f"[stageB] Checkpointed: {completed_key} ({completed_count}/{total_pending})", flush=True)
                admit_next_read()

    finally:
        reader_pool.shutdown(wait=True, cancel_futures=True)
        codebook_pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()