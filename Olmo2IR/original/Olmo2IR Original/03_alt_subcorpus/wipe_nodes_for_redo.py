#!/usr/bin/env python3
"""
Wipe ALL output (worker directories + checkpoint) for a specific set of
node IDs, so they can be fully and correctly reprocessed by
03_topic_alt.sh from scratch. Nodes not in --node-ids are left completely
untouched.

Use this for corruption incidents where partition_manifest.jsonl doesn't
cover the affected files (e.g. data written before the manifest feature
existed) -- surgical single-shard repair isn't possible without that
provenance, so a full wipe-and-redo of just the affected nodes is the
correct alternative: guaranteed no duplication (old data is gone before
any new data is written) and no gaps (everything for that node is freshly
regenerated), at the cost of full reprocessing time for those nodes only.
"""

import argparse
import re
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Wipe specific node IDs' output for a full reprocess.")
    parser.add_argument("--partition-dir", required=True, help="Path to 03_alt_subcorpus output directory.")
    parser.add_argument(
        "--node-ids", required=True,
        help="Comma-separated node IDs to wipe, e.g. '0,2,3,4,7,10,11,12,14,16,17,18,19,20,21,25,26,29,30'",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report what would be removed without deleting anything.")
    args = parser.parse_args()

    partition_dir = Path(args.partition_dir).resolve()
    if not partition_dir.exists():
        raise FileNotFoundError(f"Directory not found: {partition_dir}")

    node_ids = {int(n.strip()) for n in args.node_ids.split(",") if n.strip()}
    print(f"Wiping {len(node_ids)} node(s): {sorted(node_ids)}")

    worker_dirs_to_remove = []
    for w_dir in sorted(partition_dir.glob("worker_node*_w*")):
        match = re.search(r"worker_node(\d+)_", w_dir.name)
        if match and int(match.group(1)) in node_ids:
            worker_dirs_to_remove.append(w_dir)

    ckpts_to_remove = []
    for node_id in node_ids:
        ckpt = partition_dir / f"completed_shards_node_{node_id:03d}.json"
        if ckpt.exists():
            ckpts_to_remove.append(ckpt)

    print(f"\n{len(worker_dirs_to_remove)} worker director(ies) to remove:")
    for w_dir in worker_dirs_to_remove:
        n_files = sum(1 for _ in w_dir.rglob("*"))
        print(f"  - {w_dir} ({n_files} files)")

    print(f"\n{len(ckpts_to_remove)} checkpoint(s) to remove:")
    for ckpt in ckpts_to_remove:
        print(f"  - {ckpt}")

    other_nodes = set()
    for w_dir in partition_dir.glob("worker_node*_w*"):
        match = re.search(r"worker_node(\d+)_", w_dir.name)
        if match:
            other_nodes.add(int(match.group(1)))
    other_nodes -= node_ids
    print(f"\n{len(other_nodes)} other node(s) will be left completely untouched: {sorted(other_nodes)}")

    if args.dry_run:
        print("\n[DRY RUN] Nothing deleted.")
        return

    print("\nDeleting...")
    for w_dir in worker_dirs_to_remove:
        shutil.rmtree(w_dir)
        print(f"Removed: {w_dir}")
    for ckpt in ckpts_to_remove:
        ckpt.unlink()
        print(f"Removed: {ckpt}")

    print(
        f"\nDone. Resubmit 03_topic_alt.sh (full --array=0-31 is fine -- the "
        f"{len(other_nodes)} untouched nodes will see their checkpoints are "
        f"still complete and exit immediately; only the {len(node_ids)} wiped "
        f"node(s) will actually reprocess)."
    )


if __name__ == "__main__":
    main()
