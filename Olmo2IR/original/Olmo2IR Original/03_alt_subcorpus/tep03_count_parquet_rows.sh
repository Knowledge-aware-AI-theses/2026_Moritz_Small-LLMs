#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-count-parquet-rows
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16      # Use multiple cores for fast parallel file metadata reading
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# Directly initialize Lmod for non-interactive Slurm subshells
if [[ -f /usr/share/lmod/lmod/init/bash ]]; then
  source /usr/share/lmod/lmod/init/bash
fi

# Clear inherited module state and load standard stack
module --force purge
module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

VENV_PATH="${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}"
if [[ ! -d "$VENV_PATH" ]]; then
  echo "ERROR: Virtual environment not found at: $VENV_PATH" >&2
  exit 1
fi

source "$VENV_PATH/bin/activate"

TARGET_DIR="${1:-03_alt_subcorpus/outputs/topic_filter}"

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "ERROR: Target output directory does not exist: $TARGET_DIR" >&2
  exit 1
fi

echo "Counting rows in Parquet files under: $TARGET_DIR"

python -u - << 'EOF' "$TARGET_DIR"
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import pyarrow.parquet as pq

def count_rows_in_file(file_path: Path) -> int:
    try:
        return pq.ParquetFile(file_path).metadata.num_rows
    except Exception as e:
        print(f"Error reading metadata from {file_path}: {e}", file=sys.stderr)
        return 0

def main():
    target_dir = Path(sys.argv[1])
    parquet_files = [
        p for p in target_dir.rglob("*.parquet") 
        if not p.name.endswith(".tmp.parquet")
    ]
    
    total_files = len(parquet_files)
    print(f"Found {total_files:,} valid Parquet partition files.")
    
    total_rows = 0
    # Process metadata reads in parallel using available CPU workers
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(count_rows_in_file, p): p for p in parquet_files}
        for idx, future in enumerate(as_completed(futures), 1):
            total_rows += future.result()
            if idx % 25000 == 0 or idx == total_files:
                print(f"  Processed metadata for {idx:,}/{total_files:,} files...")

    print("\n" + "=" * 45)
    print(" PARQUET ROW COUNT SUMMARY ")
    print("=" * 45)
    print(f"Total Partition Files: {total_files:>15,}")
    print(f"Total Exact Kept Docs: {total_rows:>15,}")
    print("=" * 45)

if __name__ == "__main__":
    main()
EOF

echo "Job completed successfully."