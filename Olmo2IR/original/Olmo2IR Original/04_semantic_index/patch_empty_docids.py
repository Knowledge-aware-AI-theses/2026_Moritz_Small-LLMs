#!/usr/bin/env python
"""
Patch empty doc_ids in Stage A + recovery + Stage B outputs with stable
synthetic IDs, in place, without re-running tokenize/embed/04b.

Mirrors the actual pipeline:
  <stage_a_dir>/<part_stem>/embeddings.npz            doc_ids  1-to-1 parquet
  <tokenized_dir>/<part_stem>/chunks.npz              doc_ids  1-to-many
  <recovery_dir>/<part_stem>/recovery_embeddings.npz  doc_ids  1-to-many
  <stage_b_dir>/<part_stem>/documents.parquet         doc_id   1-to-1 parquet
  <stage_b_dir>/<part_stem>/mapping.parquet           doc_id   concatenation

Chunk counts are re-derived with the SAME arithmetic as
04aa_tokenize_rest.make_recovery_chunks:
    content_window = max_seq_length - num_special_tokens_to_add(pair=False)
    first recovery chunk starts at content_window - overlap
    stride = content_window - overlap
    skip if n_tokens <= content_window
max_seq_length and overlap are read from each partition's own
manifest_stageA_recovery.json (falling back to the tokenizer's own
model_max_length and 64 only if the manifest is missing).

Memory-safe design:
  - doc_id column is read FIRST, in 8K-row pyarrow batches, so the
    potentially-huge `text` column is never loaded for the minority of
    partitions that need no patching.
  - When text is needed, it is streamed via ParquetFile.iter_batches()
    in 256-doc chunks. Peak per-worker text memory is one batch, not
    one partition, so a single outsized partition cannot push a worker
    over its budget.
  - The spawn start method is used for the worker Pool, matching
    04aa_tokenize_rest.py and 04aa_embed_rest.py, so the fork/spawn
    interaction with multi-threaded C/Rust tokenizers never arises.

Every write is atomic (tmp + rename). Two independent checks gate every
write:
  1. Row-count check (sum of chunk counts must equal stored rows).
  2. Structural check on the stored chunk_ids pattern
     (1,2,...,n1, 1,2,...,n2, ...) — catches the case where two
     documents' counts changed in compensating directions, which the
     sum check alone would pass silently.

Corrupt input files (BadZipFile on npz, unreadable parquet, truncated
zip, etc.) are logged and skipped, not fatal — one bad partition must
not take down the batch.

Does NOT touch the source parquet by default. That is safe as long as
04aa_tokenize_rest.py is never re-run for those partitions (its
doc_id equality check would fail). Use --also-patch-source-parquet to
make parquet and downstream outputs mutually consistent under re-runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_index_common import assign_partitions


STAGE_A_EMB_NAME = "embeddings.npz"
STAGE_A_CHUNKS_NAME = "chunks.npz"
STAGE_A_RECOVERY_NAME = "recovery_embeddings.npz"
STAGE_B_DOCS_NAME = "documents.parquet"
STAGE_B_MAPPING_NAME = "mapping.parquet"

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OVERLAP_FALLBACK = 64
DEFAULT_MAX_SEQ_LENGTH_FALLBACK = 512

PROGRESS_INTERVAL_S = 5.0

# doc_id column read in 8K-row chunks (small); text streamed in 256-doc
# chunks so a single huge partition cannot push a worker above its budget.
DOC_ID_BATCH = 8192
TEXT_BATCH = 256

_GLOBAL_TOKENIZER = None
_GLOBAL_MAX_SEQ_LENGTH = None


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

class ProgressReporter:
    def __init__(self, label: str, total: int, interval_s: float = PROGRESS_INTERVAL_S) -> None:
        self.label = label
        self.total = total
        self.interval_s = interval_s
        self.done = 0
        self.start = time.monotonic()
        self.last_print = 0.0
        self.current_name: str | None = None

    def _print(self, force: bool = False) -> None:
        now = time.monotonic()
        if not (force or (now - self.last_print) >= self.interval_s):
            return
        elapsed = now - self.start
        rate = self.done / elapsed if elapsed > 0 else 0.0
        pct = 100.0 * self.done / self.total if self.total else 100.0
        if rate > 0 and self.done < self.total:
            eta = f"{(self.total - self.done) / rate:6.0f}s"
        else:
            eta = "  done"
        suffix = f"  {self.current_name}" if self.current_name else ""
        print(
            f"[{self.label}] {self.done}/{self.total} ({pct:5.1f}%) "
            f"| {rate:6.1f}/s | elapsed {elapsed:6.0f}s | ETA {eta}{suffix}",
            flush=True,
        )
        self.last_print = now

    def update(self, name: str | None = None, n: int = 1) -> None:
        self.done += n
        if name is not None:
            self.current_name = name
        self._print()

    def finish(self) -> None:
        self._print(force=True)


# ---------------------------------------------------------------------------
# Worker init
# ---------------------------------------------------------------------------

def init_worker(tokenizer_name: str) -> None:
    global _GLOBAL_TOKENIZER, _GLOBAL_MAX_SEQ_LENGTH
    _GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    msl = _GLOBAL_TOKENIZER.model_max_length
    if msl is None or msl > 100000:
        msl = DEFAULT_MAX_SEQ_LENGTH_FALLBACK
    _GLOBAL_MAX_SEQ_LENGTH = int(msl)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_empty(val) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val) is True:
            return True
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    return s == "" or s.lower() in {"nan", "none", "null"}


def synthetic_id(part_stem: str, row_idx: int) -> str:
    return f"{part_stem}__autoid_{row_idx}"


def count_recovery_chunks(n_tokens: int, content_window: int, overlap: int) -> int:
    if n_tokens <= content_window:
        return 0
    stride = content_window - overlap
    if stride <= 0:
        raise RuntimeError(
            f"invalid stride: content_window={content_window} overlap={overlap}"
        )
    n_chunks = 0
    start = content_window - overlap
    while start < n_tokens:
        n_chunks += 1
        end = min(start + content_window, n_tokens)
        if end >= n_tokens:
            break
        start += stride
    return n_chunks


def derive_part_stem(parquet_path: Path, raw_dir: Path) -> str:
    rel = parquet_path.relative_to(raw_dir)
    return str(rel).replace("/", "__").rsplit(".", 1)[0]


def safe_load_npz(path: Path) -> dict | None:
    """Load an npz into a plain dict of arrays.

    Any failure — missing file, truncated zip, bad magic, EOF mid-read,
    unexpected numpy error — is caught and logged as a warning. A single
    corrupted npz in one partition must NOT take down the whole batch.
    """
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=True) as f:
            return {k: f[k] for k in f.files}
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        print(f"[warn] {path}: npz read failed ({type(exc).__name__}: {exc})",
              flush=True)
        return None
    except Exception as exc:
        print(f"[warn] {path}: npz read failed unexpectedly "
              f"({type(exc).__name__}: {exc})", flush=True)
        return None


def atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        # np.savez appends ".npz" to any string/Path target that doesn't
        # already end in it - since our temp filename doesn't (it ends in
        # ".tmp.<pid>"), passing the path directly would silently write
        # to a DIFFERENT file than `tmp` names, and tmp.replace(path)
        # below would then fail. A file object is exempt from that
        # auto-suffix behavior.
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Per-partition patcher (runs in worker)
# ---------------------------------------------------------------------------

def patch_partition(task: dict) -> dict:
    raw_parquet = Path(task["raw_parquet"])
    part_stem = task["part_stem"]
    stage_a_dir = Path(task["stage_a_dir"])
    tokenized_dir = Path(task["tokenized_dir"])
    recovery_dir = Path(task["recovery_dir"])
    stage_b_dir = Path(task["stage_b_dir"])
    also_patch_source = task["also_patch_source"]
    dry_run = task["dry_run"]

    summary = {
        "part_stem": part_stem,
        "empty_in_parquet": 0,
        "files_patched": [],
        "skipped": None,
    }

    # ------------------------------------------------------------------
    # Stage 1: read doc_id column only (streamed, small, always safe).
    # ------------------------------------------------------------------
    try:
        pf = pq.ParquetFile(raw_parquet)
        schema_names = {f.name for f in pf.schema_arrow}
        if "doc_id" not in schema_names:
            summary["skipped"] = "no doc_id column in parquet"
            return summary

        raw_doc_ids: list = []
        for batch in pf.iter_batches(batch_size=DOC_ID_BATCH, columns=["doc_id"]):
            raw_doc_ids.extend(batch.column("doc_id").to_pylist())
    except Exception as exc:
        summary["skipped"] = (
            f"parquet doc_id read failed: {type(exc).__name__}: {exc}"
        )
        return summary

    n_docs = len(raw_doc_ids)

    new_doc_ids = []
    for i, raw in enumerate(raw_doc_ids):
        if is_empty(raw):
            new_doc_ids.append(synthetic_id(part_stem, i))
            summary["empty_in_parquet"] += 1
        else:
            new_doc_ids.append(str(raw))
    new_doc_ids_arr = np.asarray(new_doc_ids, dtype=object)

    if summary["empty_in_parquet"] == 0:
        # Minority case — the text column was never touched.
        summary["skipped"] = "no empty doc_ids"
        return summary

    # ------------------------------------------------------------------
    # Stage 2: window arithmetic from this partition's own recovery
    # manifest when present.
    # ------------------------------------------------------------------
    manifest_recovery = recovery_dir / part_stem / "manifest_stageA_recovery.json"
    if manifest_recovery.exists():
        try:
            with open(manifest_recovery, "r", encoding="utf-8") as f:
                rec_manifest = json.load(f)
            max_seq_length = int(
                rec_manifest.get("max_seq_length") or _GLOBAL_MAX_SEQ_LENGTH
            )
            overlap = int(rec_manifest.get("overlap") or DEFAULT_OVERLAP_FALLBACK)
        except (OSError, json.JSONDecodeError) as exc:
            summary["skipped"] = f"recovery manifest read failed: {exc}"
            return summary
    else:
        max_seq_length = _GLOBAL_MAX_SEQ_LENGTH
        overlap = DEFAULT_OVERLAP_FALLBACK

    special_tokens = _GLOBAL_TOKENIZER.num_special_tokens_to_add(pair=False)
    content_window = max_seq_length - special_tokens
    if content_window <= 0 or overlap >= content_window:
        summary["skipped"] = (
            f"invalid window arithmetic: max_seq_length={max_seq_length} "
            f"special_tokens={special_tokens} overlap={overlap}"
        )
        return summary

    # ------------------------------------------------------------------
    # Stage 3: stream text in small batches, compute per-doc chunk counts.
    # Only now do we touch the potentially-huge text column.
    # ------------------------------------------------------------------
    chunk_counts = np.empty(n_docs, dtype=np.int64)
    idx = 0
    try:
        for batch in pf.iter_batches(batch_size=TEXT_BATCH, columns=["text"]):
            for text in batch.column("text").to_pylist():
                n_tokens = len(
                    _GLOBAL_TOKENIZER.encode(text, add_special_tokens=False)
                )
                chunk_counts[idx] = count_recovery_chunks(
                    n_tokens, content_window, overlap
                )
                idx += 1
    except Exception as exc:
        summary["skipped"] = (
            f"parquet text stream failed: {type(exc).__name__}: {exc}"
        )
        return summary

    if idx != n_docs:
        summary["skipped"] = (
            f"streamed text rows {idx} != doc_id rows {n_docs}"
        )
        return summary

    # Once, after the stream is complete.
    recovery_doc_ids = np.repeat(new_doc_ids_arr, chunk_counts)

    # Expected chunk_id pattern: 1,2,...,n1, 1,2,...,n2, ...  This is what
    # 04aa_tokenize_rest.make_recovery_chunks produced (chunk_index restarts
    # at 1 per document). If the stored pattern doesn't match, the sum-check
    # alone would have passed a silent per-document misalignment through.
    if chunk_counts.size and int(chunk_counts.sum()) > 0:
        expected_chunk_ids = np.concatenate([
            np.arange(1, int(c) + 1, dtype=np.int32) for c in chunk_counts
        ])
    else:
        expected_chunk_ids = np.empty(0, dtype=np.int32)

    def _verify_chunk_ids(data, name):
        if "chunk_ids" not in data:
            return f"{name}: chunk_ids key missing"
        stored = np.asarray(data["chunk_ids"]).astype(np.int32, copy=False)
        if stored.shape != expected_chunk_ids.shape:
            return (f"{name}: chunk_ids shape {stored.shape} != "
                    f"expected {expected_chunk_ids.shape}")
        if not np.array_equal(stored, expected_chunk_ids):
            bad = int(np.flatnonzero(stored != expected_chunk_ids)[0])
            return (f"{name}: chunk_ids content mismatch at index {bad} "
                    f"(stored {int(stored[bad])}, expected "
                    f"{int(expected_chunk_ids[bad])}) — tokenizer drift "
                    f"or wrong text; refusing to patch")
        return None

    # --- Stage A embeddings.npz (1-to-1 with parquet) ------------------
    p_emb = stage_a_dir / part_stem / STAGE_A_EMB_NAME
    data = safe_load_npz(p_emb)
    if data is not None:
        if len(data["doc_ids"]) != n_docs:
            summary["skipped"] = (
                f"embeddings.npz rows {len(data['doc_ids'])} != parquet {n_docs}"
            )
            return summary
        data["doc_ids"] = new_doc_ids_arr
        if not dry_run:
            atomic_savez(p_emb, **data)
        summary["files_patched"].append("embeddings.npz")

    # --- chunks.npz (1-to-many) ----------------------------------------
    p_chunks = tokenized_dir / part_stem / STAGE_A_CHUNKS_NAME
    data = safe_load_npz(p_chunks)
    if data is not None:
        if len(data["doc_ids"]) != len(recovery_doc_ids):
            summary["skipped"] = (
                f"chunks.npz rows {len(data['doc_ids'])} != "
                f"derived {len(recovery_doc_ids)}"
            )
            return summary
        err = _verify_chunk_ids(data, "chunks.npz")
        if err:
            summary["skipped"] = err
            return summary
        data["doc_ids"] = recovery_doc_ids
        if not dry_run:
            atomic_savez(p_chunks, **data)
        summary["files_patched"].append("chunks.npz")

    # --- recovery_embeddings.npz (1-to-many) ---------------------------
    p_rec = recovery_dir / part_stem / STAGE_A_RECOVERY_NAME
    data = safe_load_npz(p_rec)
    if data is not None:
        if len(data["doc_ids"]) != len(recovery_doc_ids):
            summary["skipped"] = (
                f"recovery_embeddings.npz rows {len(data['doc_ids'])} != "
                f"derived {len(recovery_doc_ids)}"
            )
            return summary
        err = _verify_chunk_ids(data, "recovery_embeddings.npz")
        if err:
            summary["skipped"] = err
            return summary
        data["doc_ids"] = recovery_doc_ids
        if not dry_run:
            atomic_savez(p_rec, **data)
        summary["files_patched"].append("recovery_embeddings.npz")

    # --- documents.parquet (1-to-1) ------------------------------------
    p_docs = stage_b_dir / part_stem / STAGE_B_DOCS_NAME
    if p_docs.exists():
        try:
            df_docs = pd.read_parquet(p_docs)
        except (OSError, ValueError) as exc:
            summary["skipped"] = f"documents.parquet read failed: {exc}"
            return summary
        if len(df_docs) != n_docs:
            summary["skipped"] = (
                f"documents.parquet rows {len(df_docs)} != parquet {n_docs}"
            )
            return summary
        df_docs["doc_id"] = new_doc_ids
        if not dry_run:
            atomic_to_parquet(df_docs, p_docs)
        summary["files_patched"].append("documents.parquet")

    # --- mapping.parquet (Stage A rows, then recovery rows) ------------
    p_map = stage_b_dir / part_stem / STAGE_B_MAPPING_NAME
    if p_map.exists():
        try:
            df_map = pd.read_parquet(p_map)
        except (OSError, ValueError) as exc:
            summary["skipped"] = f"mapping.parquet read failed: {exc}"
            return summary
        concatenated = np.concatenate([new_doc_ids_arr, recovery_doc_ids])
        if len(df_map) != len(concatenated):
            summary["skipped"] = (
                f"mapping.parquet rows {len(df_map)} != derived {len(concatenated)} "
                f"(stage A {n_docs} + recovery {len(recovery_doc_ids)})"
            )
            return summary
        df_map["doc_id"] = concatenated
        if not dry_run:
            atomic_to_parquet(df_map, p_map)
        summary["files_patched"].append("mapping.parquet")

    # --- Source parquet (optional, destructive) ------------------------
    # Full read here — opt-in and rare, so the memory cost is acceptable.
    if also_patch_source:
        try:
            df_src = pd.read_parquet(raw_parquet)
        except (OSError, ValueError) as exc:
            summary["skipped"] = f"source parquet full read failed: {exc}"
            return summary
        if len(df_src) != n_docs:
            summary["skipped"] = (
                f"source parquet rows {len(df_src)} != {n_docs}"
            )
            return summary
        df_src["doc_id"] = new_doc_ids
        if not dry_run:
            atomic_to_parquet(df_src, raw_parquet)
        summary["files_patched"].append("SOURCE parquet")

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Patch empty doc_ids across Stage A / recovery / Stage B outputs."
    )
    ap.add_argument("--raw-text-dir", required=True,
                    help="Raw parquet tree (Stage A's --input-dir).")
    ap.add_argument("--stage-a-dir", required=True,
                    help="Stage A output dir (contains <part_stem>/embeddings.npz).")
    ap.add_argument("--tokenized-dir", required=True,
                    help="04aa_tokenize_rest.py --output-dir (contains chunks.npz).")
    ap.add_argument("--recovery-dir", required=True,
                    help="04aa_embed_rest.py --output-dir (recovery_embeddings.npz).")
    ap.add_argument("--stage-b-dir", required=True,
                    help="04b_build_codebooks.py --output-dir (mapping/documents.parquet).")
    ap.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    ap.add_argument("--only", default=None,
                    help="Comma-separated part_stems to restrict to.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Report which partitions would be touched, change nothing.")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="0 = all available cores.")
    ap.add_argument("--node-id", type=int, default=0,
                    help="This job's shard index, for splitting across an "
                    "sbatch array - same convention as 04aa_tokenize_rest.py.")
    ap.add_argument("--num-nodes", type=int, default=1,
                    help="Total number of shards. Partitions are assigned by "
                    "content hash (semantic_index_common.assign_partitions), "
                    "not by position, so this is stable across runs even as "
                    "the partition list itself changes size.")
    ap.add_argument("--also-patch-source-parquet", action="store_true",
                    help="Also rewrite doc_id in the source parquet (destructive).")
    ap.add_argument("--progress-interval", type=float, default=PROGRESS_INTERVAL_S)
    args = ap.parse_args()

    if not (0 <= args.node_id < args.num_nodes):
        raise ValueError(f"--node-id ({args.node_id}) must be in [0, --num-nodes) = [0, {args.num_nodes})")

    raw_dir = Path(args.raw_text_dir).resolve()
    stage_a_dir = Path(args.stage_a_dir).resolve()
    tokenized_dir = Path(args.tokenized_dir).resolve()
    recovery_dir = Path(args.recovery_dir).resolve()
    stage_b_dir = Path(args.stage_b_dir).resolve()

    only = set(args.only.split(",")) if args.only else None

    # rglob, not glob — partitions live in worker_node*/ subdirs.
    all_parquets = sorted(str(p) for p in raw_dir.rglob("*.parquet"))
    if only is not None:
        all_parquets = [
            p for p in all_parquets if derive_part_stem(Path(p), raw_dir) in only
        ]

    total_before_sharding = len(all_parquets)
    all_parquets = assign_partitions(all_parquets, args.node_id, args.num_nodes)
    all_parquets = [Path(p) for p in all_parquets]

    print(
        f"[scan] node {args.node_id}/{args.num_nodes}: "
        f"{len(all_parquets)}/{total_before_sharding} partition(s) assigned to this shard"
        + (f"  (restricted to --only set of {len(only)})" if only else ""),
        flush=True,
    )
    if not all_parquets:
        print("[done] nothing to do.")
        return

    matched = 0
    for p in all_parquets:
        if (stage_a_dir / derive_part_stem(p, raw_dir)).exists():
            matched += 1
    print(
        f"[scan] sanity check: {matched}/{len(all_parquets)} derived "
        f"part_stems exist under {stage_a_dir}",
        flush=True,
    )
    if matched == 0:
        raise SystemExit(
            f"[fatal] none of the {len(all_parquets)} derived part_stems "
            f"exist under {stage_a_dir}. Verify that --raw-text-dir here "
            f"is the same directory that 04aa_tokenize_rest.py used as "
            f"--input-dir (compare realpath on both)."
        )
    if matched < len(all_parquets) // 2:
        print(
            f"[warn] fewer than half of the derived part_stems resolve to "
            f"a directory under {stage_a_dir}. Some partitions may be "
            f"missing from Stage A's output, or the trees are partially "
            f"misaligned. Continuing, but check the per-partition [skip] "
            f"lines that follow.",
            flush=True,
        )

    if args.num_workers > 0:
        num_workers = args.num_workers
    else:
        try:
            num_workers = len(os.sched_getaffinity(0))
        except AttributeError:
            num_workers = os.cpu_count() or 1

    tasks = [{
        "raw_parquet": str(p),
        "part_stem": derive_part_stem(p, raw_dir),
        "stage_a_dir": str(stage_a_dir),
        "tokenized_dir": str(tokenized_dir),
        "recovery_dir": str(recovery_dir),
        "stage_b_dir": str(stage_b_dir),
        "also_patch_source": args.also_patch_source_parquet,
        "dry_run": args.dry_run,
    } for p in all_parquets]

    progress = ProgressReporter("patch", len(tasks),
                                interval_s=args.progress_interval)
    affected: list[str] = []
    skipped_errors: list[tuple[str, str]] = []

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(args.embedding_model,),
    ) as pool:
        for summary in pool.imap_unordered(patch_partition, tasks, chunksize=1):
            progress.update(name=summary["part_stem"])
            if summary["skipped"]:
                if summary["skipped"] != "no empty doc_ids":
                    skipped_errors.append(
                        (summary["part_stem"], summary["skipped"])
                    )
                    print(
                        f"[skip] {summary['part_stem']}: {summary['skipped']}",
                        flush=True,
                    )
                continue
            affected.append(summary["part_stem"])
            print(
                f"[patch] {summary['part_stem']}: "
                f"{summary['empty_in_parquet']} empty doc_id(s) "
                f"-> {','.join(summary['files_patched'])}",
                flush=True,
            )
    progress.finish()

    print(f"\n[done] {'would patch' if args.dry_run else 'patched'} "
          f"{len(affected)} partition(s).", flush=True)
    if skipped_errors:
        print(f"[done] {len(skipped_errors)} partition(s) skipped due to "
              f"errors — see [skip] lines above.", flush=True)

    if args.dry_run:
        for s in affected:
            print(f"    {s}", flush=True)
        print("\n[dry-run] no files were modified.", flush=True)
        return

    print("\nNext steps:", flush=True)
    print("  - Re-run ONLY finish_sem_trace_codebook.py:", flush=True)
    print("      sbatch slurm/05_finish_alt_trace.sh", flush=True)
    print("    Phase 1 + Phase 2 caches in 05_alt_tracing/outputs_complete/cache/", flush=True)
    print("    remain valid: vectors and cluster assignments are unchanged by", flush=True)
    print("    a doc_id patch, so only metadata resolution needs to redo.", flush=True)
    print("  - If you ever re-run 04aa_tokenize_rest.py for these partitions,", flush=True)
    print("    either pass --also-patch-source-parquet on this run, or extend", flush=True)
    print("    its doc_id check to tolerate empty values.", flush=True)
    print("  - For any [skip] lines above: those partitions were NOT patched.", flush=True)
    print("    A corrupt chunks.npz / recovery_embeddings.npz can be fixed with", flush=True)
    print("    04aa_repair_broken_partitions.py, then re-run this script with", flush=True)
    print("    --only on the skipped part_stems.", flush=True)


if __name__ == "__main__":
    main()