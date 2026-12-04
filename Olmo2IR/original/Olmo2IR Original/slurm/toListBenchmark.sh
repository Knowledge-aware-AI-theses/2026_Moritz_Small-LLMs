#!/usr/bin/env bash
#SBATCH --job-name=npz-load-test
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

if [[ -f /usr/share/lmod/lmod/init/bash ]]; then
    source /usr/share/lmod/lmod/init/bash
fi

module --force purge
module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"

mkdir -p logs

VENV_PATH="${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}"
source "$VENV_PATH/bin/activate"

python -u - <<'PY'
from pathlib import Path
import numpy as np
import json
import time

p = Path("04_semantic_index/outputs_stageA_recovery_tokens")
f = next(p.rglob("chunks.npz"))

print("File:", f)
print("Size:", f.stat().st_size / 1024**3, "GiB")

t = time.time()
d = np.load(f, allow_pickle=True)
print("load:", time.time() - t, "seconds")

t0 = time.time()
# Load arrays into memory up front
input_ids_arr = d["input_ids"]
doc_ids_arr = d["doc_ids"]
print("array extraction:", time.time() - t0, "seconds")

# Option A: Single bulk conversion call (Fastest if array is homogeneous/padded)
t0 = time.time()
try:
    recs_a = [{"input_ids": row} for row in input_ids_arr.tolist()]
    print("Option A (bulk tolist):", time.time() - t0, "seconds | records:", len(recs_a))
except Exception as e:
    print("Option A failed:", e)

# Option B: Convert individual entries without d["input_ids"][i] slice lookup overhead
t0 = time.time()
recs_b = [{"input_ids": x.tolist()} for x in input_ids_arr]
print("Option B (per-element x.tolist()):", time.time() - t0, "seconds | records:", len(recs_b))

# Full record assembly benchmark (similar to production pipeline)
t0 = time.time()
doc_ids = doc_ids_arr.tolist()
input_ids = input_ids_arr.tolist()
recs = [
    {"doc_id": doc_ids[i], "input_ids": input_ids[i]}
    for i in range(len(doc_ids))
]
print("Full record zip conversion:", time.time() - t0, "seconds | records:", len(recs))
PY