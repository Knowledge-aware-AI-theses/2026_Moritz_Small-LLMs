#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=500G
#SBATCH --time=24:00:00

module load release/24.10
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../newVenvOldBroken/bin/activate  

echo "Environment activated"

which python
python --version

echo "start to calc distances between triples and sentences"

python distanceCalculation.py 

echo "promptsWithEmbeddingsAndDistances.jsonl has been built"