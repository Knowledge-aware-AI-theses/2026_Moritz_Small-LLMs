#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=500G
#SBATCH --gres=gpu:3
#SBATCH --gpus-per-task=3
#SBATCH --time=02:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../tinyLLMVenvFaithful/bin/activate  

echo "Environment activated"

#pip install duckdb annoy numpy pandas tqdm sentence-transformers

which python
python --version

echo "start to search for closest sentences to triples"

python findClosestSentencesToTriples.py 

echo "promptsWithClosestSentence.jsonl has been built"