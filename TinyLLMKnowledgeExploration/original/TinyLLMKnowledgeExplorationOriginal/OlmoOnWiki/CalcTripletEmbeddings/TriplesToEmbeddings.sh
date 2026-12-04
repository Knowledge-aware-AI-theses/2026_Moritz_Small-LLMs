#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time=02:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../../tinyLLMVenvFaithful/bin/activate  


echo "Environment activated"

which python
python --version

echo "start calculating embeddings from triples"

python TriplesToEmbeddings.py 

echo "responsesWithEmbeddings.jsonl has been built"