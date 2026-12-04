#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --job-name=build_wiki_duckdb

module load release/24.04
module load GCCcore/13.3.0
module load Python/3.12.3

source ../../tinyLLMVenvFaithful/bin/activate

echo "Environment activated"
which python
python --version

echo "=== Assuming the DB already exists ==="
python - << 'EOF'
import duckdb

print("Connecting to DuckDB...")
con = duckdb.connect("wikiSubset.duckdb")

print("Running VACUUM (this may take a while)...")
con.execute("VACUUM")

print("VACUUM completed.")
con.close()
EOF

echo "=== All steps finished ==="
