import json
from pathlib import Path

INPUT_DIR = Path("../olmo-mix-1124")
OUTPUT_DIR = Path("03_alt_subcorpus/outputs/topic_filter")
NUM_NODES = 32

SHARD_EXTENSIONS = (
    ".json.gz", ".jsonl.gz",
    ".json.zst", ".jsonl.zst",
    ".json.zstd", ".jsonl.zstd",
)

all_shards = sorted(
    str(p)
    for p in INPUT_DIR.rglob("*")
    if p.is_file() and p.name.endswith(SHARD_EXTENSIONS)
)

print(f"Total shards: {len(all_shards)}")
print()

all_finished = True

for node_id in range(NUM_NODES):
    assigned = all_shards[node_id::NUM_NODES]

    checkpoint_file = (
        OUTPUT_DIR /
        f"completed_shards_node_{node_id:03d}.json"
    )

    if not checkpoint_file.exists():
        completed = set()
    else:
        with open(checkpoint_file) as f:
            completed = set(json.load(f)["completed_shards"])

    pending = [s for s in assigned if s not in completed]

    if pending:
        all_finished = False
        print(
            f"node {node_id:2}: "
            f"{len(completed):4}/{len(assigned):4} completed, "
            f"{len(pending):4} PENDING"
        )
    else:
        print(
            f"node {node_id:2}: "
            f"{len(completed):4}/{len(assigned):4} completed ✓"
        )

print()

if all_finished:
    print("ALL NODES FINISHED ✓")
else:
    print("PROCESSING NOT FINISHED")