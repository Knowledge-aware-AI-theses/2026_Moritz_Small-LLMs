import argparse
import gzip
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Set
import random
import shutil

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

try:
    import zstandard as zstd
except ImportError:
    zstd = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from olmo2ir.pipeline_utils import load_target_topics, resolve_topic_collection_path
from olmo2ir.topic_classifier import build_topic_classifier

DEFAULT_REPO = "allenai/dolma3-fasttext-weborganizer-topic-classifier"
DEFAULT_FILENAME = "model.bin"
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"
DOCS_PER_PARQUET = 20000

SHARD_EXTENSIONS = (".json.gz", ".jsonl.gz", ".json.zst", ".jsonl.zst", ".json.zstd", ".jsonl.zstd")


def discover_shards_multi(input_root: Path) -> list[Path]:
    data_root = input_root / "data" if (input_root / "data").is_dir() else input_root
    shards = [p for p in data_root.rglob("*") if p.is_file() and p.name.endswith(SHARD_EXTENSIONS)]
    return sorted(shards)


@contextmanager
def open_shard(path: str):
    if path.endswith((".zst", ".zstd")):
        if zstd is None:
            raise SystemExit(
                "Found a .zst/.zstd shard but the `zstandard` package isn't installed. "
                "Run `pip install zstandard` in the active venv."
            )
        with open(path, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                yield io.TextIOWrapper(reader, encoding="utf-8")
    else:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield f


# Global process-local state
_CLASSIFIER = None
_TARGET_TOPICS: set[str] = set()
_WORKER_OUTPUT_DIR = None
_WORKER_PART_IDX = 0


def get_model_path(custom_path=None):
    if custom_path and os.path.exists(custom_path):
        return custom_path
    print(f"Resolving fastText model from HF Hub ({DEFAULT_REPO})...")
    return hf_hub_download(
        repo_id=DEFAULT_REPO,
        filename=DEFAULT_FILENAME,
        cache_dir=os.environ.get("HF_HUB_CACHE"),
    )


def init_worker(fasttext_model_path, keyword_topic_map_path, target_topics, output_dir, node_id=0):
    global _CLASSIFIER, _TARGET_TOPICS, _WORKER_OUTPUT_DIR, _WORKER_PART_IDX
    
    _CLASSIFIER = build_topic_classifier(fasttext_model_path, keyword_topic_map_path)
    _TARGET_TOPICS = set(target_topics)
    
    # Robust worker-id extraction (same as before)
    worker_name = mp.current_process().name
    match = re.search(r"-(\d+)$", worker_name)
    local_worker_num = match.group(1) if match else str(os.getpid())
    worker_id = f"node{node_id:03d}_w{local_worker_num}"
    
    _WORKER_OUTPUT_DIR = Path(output_dir) / f"worker_{worker_id}"
    _WORKER_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Resume partition numbering from existing files
    existing_partitions = sorted(_WORKER_OUTPUT_DIR.glob("partition_*.parquet"))
    if existing_partitions:
        existing_idxs = set()
        highest_idx = 0
        for p in existing_partitions:
            match = re.search(r"partition_(\d+)\.parquet$", p.name)
            if match:
                idx = int(match.group(1))
                existing_idxs.add(idx)
                if idx >= highest_idx:
                    highest_idx = idx + 1  # Next available index
        _WORKER_PART_IDX = highest_idx

        # Diagnostic only: resuming at highest+1 does NOT fill gaps in the
        # sequence (e.g. a corrupt partition_00005.parquet that got deleted
        # by repair_partitions.py). This worker will never revisit index 5
        # -- the only real fix is the provenance-manifest-based repair path
        # (see partition_manifest.jsonl / repair_partitions.py --use-manifest),
        # which knows which SHARD to rerun. This warning exists so a gap is
        # visible in the logs immediately rather than discovered later as a
        # "Parquet magic bytes not found" crash three pipeline stages away.
        missing_idxs = sorted(set(range(highest_idx)) - existing_idxs)
        if missing_idxs:
            print(
                f"[worker {worker_id}] WARNING: gap detected in partition sequence -- "
                f"missing {len(missing_idxs)} of {highest_idx} expected files: {missing_idxs}. "
                f"Numbering will resume at {highest_idx} WITHOUT filling this gap. "
                f"Use repair_partitions.py --use-manifest to identify and rerun the "
                f"owning shard(s) if partition_manifest.jsonl covers them."
            )
        print(f"[worker {worker_id}] Resuming from partition {_WORKER_PART_IDX} "
              f"({len(existing_partitions)} existing partitions)")
    else:
        _WORKER_PART_IDX = 0
        print(f"[worker {worker_id}] Starting fresh (no existing partitions)")
    
    print(f"[worker {worker_id}] Output: {_WORKER_OUTPUT_DIR}")


def _verify_parquet_footer(path: Path) -> bool:
    """Cheap sanity check that a just-written parquet file is actually
    readable -- reads only the footer/metadata, not the row data, so this
    is fast even for a 20000-row partition. Catches the rare case where the
    underlying write silently produced bad bytes without to_parquet ever
    raising an exception (e.g. a flaky network filesystem) -- the atomic
    rename alone only protects against a hard kill mid-write, not this."""
    try:
        pq.ParquetFile(path).metadata
        return True
    except Exception:
        return False


def write_partition_with_fallback(docs, output_dir, part_idx, max_retries=5):
    """
    Write a partition with:
    1. Retries with exponential backoff
    2. Fallback to a temporary directory with .tmp extension
    3. Attempt to move from temp to final location
    4. Cleanup of stale temp files
    """
    if not docs:
        return part_idx
    
    final_file = output_dir / f"partition_{part_idx:05d}.parquet"
    temp_file = output_dir / f"partition_{part_idx:05d}.tmp.parquet"
    fallback_dir = Path("/tmp") / f"olmo2ir_fallback_{os.getpid()}"
    fallback_dir.mkdir(parents=True, exist_ok=True)

    # Defense in depth: this file's directory is meant to be exclusive to
    # one worker (see init_worker's worker_id derivation). If it already
    # exists, something is colliding -- fail loudly rather than silently
    # overwriting another worker's data, which is exactly what happened
    # before the worker_id fix.
    if final_file.exists():
        raise RuntimeError(
            f"Refusing to overwrite existing partition file: {final_file}. "
            f"This indicates a worker-id collision -- investigate before proceeding."
        )
    
    # Try writing to final location with retries. Always write to a .tmp
    # file first and rename into place -- rename() within the same
    # directory/filesystem is atomic on POSIX, so readers (and this script,
    # on resume) only ever see either the old state or a fully-written
    # final_file, never a partial one. A hard kill (SLURM time limit, OOM
    # killer, node failure) mid-write during to_parquet() can't raise a
    # catchable Python exception, so a direct-to-final-path write can leave
    # a truncated file at final_file with no error ever logged -- that's
    # exactly the "Parquet magic bytes not found in footer" corruption
    # this pipeline hit. Writing to temp_file first means a kill mid-write
    # just leaves an orphaned .tmp.parquet, which repair_partitions.py
    # already detects and removes -- final_file is never exposed in a
    # half-written state.
    for attempt in range(max_retries):
        try:
            pd.DataFrame(docs).to_parquet(temp_file, index=False)
            if temp_file.stat().st_size == 0:
                raise OSError(f"Wrote a zero-byte temp file: {temp_file}")
            temp_file.rename(final_file)
            if _verify_parquet_footer(final_file):
                return part_idx + 1
            # to_parquet raised nothing, but the written file doesn't
            # actually parse (e.g. a flaky filesystem silently corrupted
            # the write). Don't leave a bad file at final_file for a
            # downstream reader -- or this script's own resume logic on a
            # future retry -- to trust; remove it and fall into the same
            # retry path as a raised exception.
            print(f"Warning: wrote {final_file} but footer verification failed -- treating as a failed write.")
            final_file.unlink(missing_ok=True)
            raise OSError("parquet footer verification failed after write")
        except (OSError, IOError) as e:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"Warning: Write failed (attempt {attempt+1}/{max_retries}) to {final_file}: {e}")
                print(f"  Retrying in {wait_time:.2f}s...")
                time.sleep(wait_time)
            else:
                # Final attempt failed - try the fallback location
                print(f"ERROR: All retries failed for {final_file}. Attempting fallback...")
                try:
                    pd.DataFrame(docs).to_parquet(temp_file, index=False)
                    if temp_file.stat().st_size > 0:
                        print(f"Wrote to temporary file: {temp_file}")
                        print(f"Attempting to move to final location...")
                        time.sleep(2)  # Give filesystem a moment
                        temp_file.rename(final_file)
                        if _verify_parquet_footer(final_file):
                            print(f"Successfully moved to {final_file}")
                            return part_idx + 1
                        print(f"Warning: fallback write to {final_file} failed footer verification.")
                        final_file.unlink(missing_ok=True)
                except Exception as e2:
                    print(f"Temp file write failed: {e2}")
                
                # Ultimate fallback - write to /tmp with unique name
                try:
                    fallback_file = fallback_dir / f"partition_{part_idx:05d}_{int(time.time())}.parquet"
                    pd.DataFrame(docs).to_parquet(fallback_file, index=False)
                    if not _verify_parquet_footer(fallback_file):
                        raise RuntimeError(f"Fallback write to {fallback_file} failed footer verification.")
                    print(f"WARNING: Wrote to fallback location: {fallback_file}")
                    print(f"  This file must be moved manually to: {final_file}")
                    print(f"  Run: mv {fallback_file} {final_file}")
                    
                    # Write a manifest file tracking fallback files
                    manifest = output_dir / "fallback_manifest.txt"
                    with open(manifest, 'a') as f:
                        f.write(f"{fallback_file} -> {final_file}\n")
                    
                    return part_idx + 1
                except Exception as e3:
                    print(f"CRITICAL: Even fallback write failed: {e3}")
                    raise
    
    return part_idx


def append_manifest_entry(output_dir: Path, part_idx: int, shard_path: str, doc_count: int) -> None:
    """Record which shard produced a given partition file. This is the
    piece that was missing before: checkpointing happens at shard
    granularity, writing happens at partition-file granularity, and
    nothing linked the two -- so once a partition file was deleted (e.g.
    by repair_partitions.py after finding it corrupt), there was no way to
    know which shard needed to be rerun to regenerate it, and no way to
    tell whether that shard's checkpoint entry needed to be cleared.
    Append-only, one writer per worker directory (enforced by the
    worker-id collision guard above), so no locking needed."""
    manifest_path = output_dir / "partition_manifest.jsonl"
    entry = {
        "partition": f"partition_{part_idx:05d}.parquet",
        "shard": shard_path,
        "docs": doc_count,
        "timestamp": time.time(),
    }
    with open(manifest_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def process_shard(args_tuple):
    """Worker task with retry logic for file writes."""
    global _CLASSIFIER, _TARGET_TOPICS, _WORKER_OUTPUT_DIR, _WORKER_PART_IDX
    
    shard_path, min_score, top_k = args_tuple
    
    classifier = _CLASSIFIER
    target_topics = _TARGET_TOPICS
    worker_output_dir = _WORKER_OUTPUT_DIR
    
    valid_docs = []
    # Resume this worker's partition numbering where the last shard left
    # off -- Pool workers are long-lived and handle many shards over their
    # lifetime (imap_unordered reuses the same process), so resetting to 0
    # on every call made every shard after a worker's first one collide
    # with partition_00000.parquet written by that same worker earlier.
    part_idx = _WORKER_PART_IDX
    docs_processed = 0
    
    def write_batch(docs, current_idx):
        next_idx = write_partition_with_fallback(docs, worker_output_dir, current_idx)
        if next_idx != current_idx:
            # A file was actually written at current_idx (write_partition_
            # with_fallback returns current_idx unchanged, not next_idx,
            # when docs is empty -- see its early `if not docs: return
            # part_idx` -- so this comparison is how we know a write
            # really happened here rather than just re-deriving it).
            append_manifest_entry(worker_output_dir, current_idx, shard_path, len(docs))
        return next_idx
    
    try:
        with open_shard(shard_path) as f:
            for line in f:
                if not line.strip():
                    continue
                doc = json.loads(line)
                text = doc.get("text", "").replace("\n", " ")

                predicted = classifier.predict(text, top_k=top_k, min_score=min_score)
                predicted_labels = {row["label"] for row in predicted}

                if target_topics.intersection(predicted_labels):
                    valid_docs.append({
                        "doc_id": doc.get("id", ""),
                        "text": doc["text"],
                        "topic_labels": sorted(predicted_labels),
                    })
                    docs_processed += 1
                    
                    if len(valid_docs) >= DOCS_PER_PARQUET:
                        part_idx = write_batch(valid_docs, part_idx)
                        valid_docs = []
        
        # Write remaining docs
        if valid_docs:
            part_idx = write_batch(valid_docs, part_idx)
        
        return {
            'shard': shard_path,
            'partitions': part_idx,
            'docs': docs_processed,
            'success': True
        }
    except Exception as e:
        print(f"ERROR processing shard {shard_path}: {e}")
        return {
            'shard': shard_path,
            'partitions': part_idx,
            'docs': docs_processed,
            'success': False,
            'error': str(e)
        }
    finally:
        # Persist wherever part_idx actually ended up -- including partial
        # progress on the exception path -- so the *next* shard this
        # worker picks up continues numbering correctly instead of
        # re-colliding with files this shard already wrote.
        _WORKER_PART_IDX = part_idx


class ShardCheckpointManager:
    """Tracks which shards have been processed for resumability."""
    
    def __init__(self, output_dir, node_id):
        self.output_dir = Path(output_dir)
        self.node_id = node_id
        self.checkpoint_file = self.output_dir / f"completed_shards_node_{node_id:03d}.json"
        self.completed_shards: Set[str] = set()
        self._load()
    
    def _load(self):
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, 'r') as f:
                    data = json.load(f)
                    self.completed_shards = set(data.get('completed_shards', []))
                print(f"[node {self.node_id}] Loaded checkpoint: {len(self.completed_shards)} shards completed")
            except Exception as e:
                print(f"[node {self.node_id}] Warning: Could not load checkpoint: {e}")
                self.completed_shards = set()
    
    def mark_completed(self, shard_path):
        """Mark a shard as completed and save checkpoint with retry logic."""
        self.completed_shards.add(shard_path)
        self._save_with_retry()
    
    def _save_with_retry(self, max_retries=5):
        """Save checkpoint with retry logic for I/O errors."""
        tmp_file = self.checkpoint_file.with_suffix('.tmp')
        
        for attempt in range(max_retries):
            try:
                with open(tmp_file, 'w') as f:
                    json.dump({
                        'completed_shards': list(self.completed_shards),
                        'node_id': self.node_id,
                        'timestamp': time.time()
                    }, f)
                tmp_file.rename(self.checkpoint_file)
                return  # Success
            except (OSError, IOError) as e:
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) + random.uniform(0, 1)
                    print(f"[node {self.node_id}] Checkpoint save failed (attempt {attempt+1}/{max_retries}): {e}")
                    print(f"  Retrying in {wait_time:.2f}s...")
                    time.sleep(wait_time)
                else:
                    print(f"[node {self.node_id}] CRITICAL: Failed to save checkpoint after {max_retries} attempts")
                    # Don't raise - we can continue processing but the checkpoint won't be saved
                    # The worst case is we reprocess some shards on restart
                    break
    
    def get_pending_shards(self, all_shards):
        return [s for s in all_shards if s not in self.completed_shards]


def assign_shards(all_shards, node_id, num_nodes):
    all_shards_sorted = sorted(all_shards)
    return all_shards_sorted[node_id::num_nodes]


def main():
    parser = argparse.ArgumentParser(description="Topic filter and partition corpus with checkpointing.")
    parser.add_argument("--input-dir", type=str, required=True, help="Path to raw shards")
    parser.add_argument("--output-dir", type=str, required=True, help="Path to write Parquet partitions")
    parser.add_argument("--fasttext-model", type=str, default=None, help="Path to fasttext model.bin")
    parser.add_argument("--keyword-topic-map", type=str, default=None, help="Optional keyword->topic map")
    parser.add_argument("--min-score", type=float, default=0.0, help="Minimum probability threshold")
    parser.add_argument("--topic-collection", type=str, required=True, help="Path to topic_collection.json")
    parser.add_argument("--max-target-topics", type=int, default=11, help="Top N topics to use")
    parser.add_argument("--top-k", type=int, default=2, help="Number of topic predictions per document")
    parser.add_argument("--workers", type=int, default=32, help="Number of parallel worker processes")
    parser.add_argument("--multiprocessing-start-method", choices=("spawn", "forkserver", "fork"), 
                        default=DEFAULT_MULTIPROCESSING_START_METHOD)
    parser.add_argument("--node-id", type=int, default=0, help="0-indexed ID of this node")
    parser.add_argument("--num-nodes", type=int, default=1, help="Total number of nodes")
    parser.add_argument("--force-restart", action="store_true", help="Ignore checkpoints and restart from scratch")

    args = parser.parse_args()

    if args.workers > 32:
        print(f"Warning: --workers={args.workers} exceeds recommended maximum. Capping to 32.")
        args.workers = 32

    if not (0 <= args.node_id < args.num_nodes):
        raise ValueError(f"--node-id ({args.node_id}) must be in [0, --num-nodes) = [0, {args.num_nodes})")

    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.force_restart:
        checkpoint_file = Path(args.output_dir) / f"completed_shards_node_{args.node_id:03d}.json"
        if checkpoint_file.exists():
            checkpoint_file.unlink()
            print(f"[node {args.node_id}] Forced restart: removed checkpoint file")
    
    checkpoint_mgr = ShardCheckpointManager(args.output_dir, args.node_id)

    model_path = get_model_path(args.fasttext_model)
    print(f"[node {args.node_id}/{args.num_nodes}] Using fastText model at: {model_path}")

    topic_collection_path = resolve_topic_collection_path(Path(args.topic_collection), args.top_k)
    target_topics, available_target_topics = load_target_topics(
        topic_collection_path, max_topics=args.max_target_topics
    )
    if not target_topics:
        raise SystemExit("Topic collection has no topics.")
    print(f"[node {args.node_id}] Using {len(target_topics)} target topics")

    all_shards = [str(p) for p in discover_shards_multi(Path(args.input_dir))]
    if not all_shards:
        raise SystemExit(f"No shards found under --input-dir {args.input_dir}")
    
    my_shards = assign_shards(all_shards, args.node_id, args.num_nodes)
    pending_shards = checkpoint_mgr.get_pending_shards(my_shards)
    
    print(
        f"[node {args.node_id}/{args.num_nodes}] "
        f"{len(my_shards)} shards assigned, "
        f"{len(pending_shards)} pending ({len(checkpoint_mgr.completed_shards)} completed)."
    )

    if not pending_shards:
        print(f"[node {args.node_id}] All shards processed. Nothing to do!")
        return

    tasks = [(s, args.min_score, args.top_k) for s in pending_shards]

    start_time = time.monotonic()
    shards_done = 0
    total_partitions = 0
    total_docs = 0
    failed_shards = []

    mp_context = mp.get_context(args.multiprocessing_start_method)
    with mp_context.Pool(
        processes=args.workers,
        initializer=init_worker,
        initargs=(model_path, args.keyword_topic_map, target_topics, args.output_dir, args.node_id),
    ) as pool:
        for result in pool.imap_unordered(process_shard, tasks):
            if result['success']:
                checkpoint_mgr.mark_completed(result['shard'])
                shards_done += 1
                total_partitions += result['partitions']
                total_docs += result['docs']
            else:
                failed_shards.append(result['shard'])
                print(f"[node {args.node_id}] Shard failed: {result['shard']}")
                print(f"  Error: {result.get('error', 'Unknown error')}")

            if (shards_done + len(failed_shards)) % 10 == 0 or (shards_done + len(failed_shards)) == len(pending_shards):
                elapsed = time.monotonic() - start_time
                completed = shards_done + len(failed_shards)
                rate = completed / elapsed if elapsed > 0 else 0.0
                remaining = len(pending_shards) - completed
                eta_s = remaining / rate if rate > 0 else float("inf")
                print(
                    f"[node {args.node_id}] {shards_done} succeeded, {len(failed_shards)} failed, "
                    f"{remaining} remaining ({rate:.3f} shards/s, ETA {eta_s / 3600:.2f} h), "
                    f"{total_partitions} partitions, {total_docs:,} docs kept"
                )

    # Print summary
    print(f"[node {args.node_id}] Processing complete.")
    print(f"  Successfully processed: {shards_done} shards")
    print(f"  Failed: {len(failed_shards)} shards")
    print(f"  Total partitions: {total_partitions}, Total docs kept: {total_docs:,}")
    
    if failed_shards:
        print(f"  Failed shards: {failed_shards}")
        # Write failed shards to a file for manual inspection
        failed_file = Path(args.output_dir) / f"failed_shards_node_{args.node_id:03d}.json"
        with open(failed_file, 'w') as f:
            json.dump({
                'node_id': args.node_id,
                'failed_shards': failed_shards,
                'timestamp': time.time()
            }, f)
        print(f"  Failed shards written to: {failed_file}")


if __name__ == "__main__":
    main()