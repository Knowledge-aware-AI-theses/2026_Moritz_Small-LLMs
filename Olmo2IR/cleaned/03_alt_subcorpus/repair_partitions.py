#!/usr/bin/env python3
"""
Scan for corrupted or truncated Parquet files, delete them, and prune ONLY 
the affected shard references from completed_shards_node_*.json so that
topic_based_filter.py only recomputes missing data.
"""

import argparse
import json
import re
from pathlib import Path


import pyarrow.parquet as pq


def is_parquet_valid(path: Path) -> bool:
    """Check if a parquet file is readable and non-empty. Reads only the
    footer/metadata, not the row data -- across 100k+ partition files a
    full pd.read_parquet() per file would be far slower for no extra
    signal, since a truncated/corrupt write shows up at the footer."""
    try:
        if path.stat().st_size == 0:
            return False
        pq.ParquetFile(path).metadata
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Repair corrupt Parquet partitions selectively.")
    parser.add_argument("--partition-dir", required=True, help="Path to 03_alt_subcorpus output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and report without deleting files or modifying checkpoints.")
    parser.add_argument(
        "--reset-checkpoints",
        action="store_true",
        help="DANGEROUS, off by default. Also clear completed_shards_node_*.json for any node "
             "with a corrupt file, forcing topic_based_filter.py to reprocess EVERY shard on "
             "that node from scratch. topic_based_filter.py has no within-shard resume and no "
             "dedup against already-written docs, so this will duplicate every document from "
             "every shard on that node that had already completed successfully -- not just the "
             "shard that produced the corrupt file. The per-shard checkpoint state is normally "
             "already correct on its own (a shard is only ever marked complete after it fully "
             "finishes); deleting the corrupt file below is almost always the entire fix. Only "
             "use this if you have another specific reason to believe a node's checkpoint state "
             "itself is wrong, not just because a corrupt file was found.",
    )
    args = parser.parse_args()

    partition_dir = Path(args.partition_dir).resolve()
    if not partition_dir.exists():
        raise FileNotFoundError(f"Directory not found: {partition_dir}")

    all_parquets = list(partition_dir.rglob("*.parquet"))
    print(f"Scanning {len(all_parquets)} Parquet files in {partition_dir}...")

    corrupt_files: list[Path] = []
    affected_worker_dirs: set[Path] = set()

    for p in all_parquets:
        # Catch lingering .tmp files or unreadable Parquet files
        if p.name.endswith(".tmp.parquet") or not is_parquet_valid(p):
            corrupt_files.append(p)
            affected_worker_dirs.add(p.parent)

    print(f"\nScan complete. Found {len(corrupt_files)} corrupted or incomplete file(s).")

    if not corrupt_files:
        print("All partition files are healthy!")
        return

    print("\nAffected worker output directories:")
    for w_dir in affected_worker_dirs:
        print(f"  - {w_dir.name}")

    if args.dry_run:
        print("\n[DRY RUN] Corrupted files to be removed:")
        for f in corrupt_files:
            print(f"  - {f}")
        return

    # 1. Delete bad files
    print("\nDeleting corrupted partition files...")
    for f in corrupt_files:
        try:
            f.unlink()
            print(f"Deleted corrupt file: {f}")
        except OSError as e:
            print(f"Failed to delete {f}: {e}")

    print(f"\nRemoved {len(corrupt_files)} corrupt/incomplete file(s).")

    if not args.reset_checkpoints:
        print(
            "\nCheckpoints were left untouched (default, safe behavior). The shard(s) that "
            "produced these files are already correctly tracked as pending or completed in "
            "completed_shards_node_*.json -- no further action needed before resubmitting "
            "03_topic_alt.sh. Pass --reset-checkpoints only if you have a separate, specific "
            "reason to force a full node reprocess."
        )
        print("\nRepair finished! You can now re-run `03_topic_alt.sh`.")
        return

    # 2. Selectively update completed_shards_node_*.json checkpoints
    # If a worker wrote a corrupted file, we clear the checkpoint file for that node
    # so topic_based_filter.py picks up raw shards again for re-filtering.
    checkpoint_files = list(partition_dir.glob("completed_shards_node_*.json"))
    
    # Map worker directory name (e.g., worker_node001_w2) to node_id (1)
    affected_node_ids = set()
    for w_dir in affected_worker_dirs:
        match = re.search(r"worker_node(\d+)_", w_dir.name)
        if match:
            affected_node_ids.add(int(match.group(1)))

    if checkpoint_files and affected_node_ids:
        print(f"\n--reset-checkpoints given: pruning checkpoints for node IDs: {sorted(list(affected_node_ids))}")
        print("WARNING: this forces those nodes to reprocess EVERY assigned shard, duplicating")
        print("the data of any shard that had already completed successfully. Make sure that's")
        print("actually what you want before this runs.")
        for ckpt in checkpoint_files:
            node_match = re.search(r"completed_shards_node_(\d+)\.json", ckpt.name)
            if node_match:
                node_id = int(node_match.group(1))
                if node_id in affected_node_ids:
                    # Clear checkpoint for affected nodes so pending shards rerun
                    ckpt.unlink()
                    print(f"Pruned node checkpoint to trigger rerun: {ckpt.name}")

    print("\nRepair finished! You can now re-run `03_topic_alt.sh`. Unaffected nodes/shards will be skipped.")


if __name__ == "__main__":
    main()