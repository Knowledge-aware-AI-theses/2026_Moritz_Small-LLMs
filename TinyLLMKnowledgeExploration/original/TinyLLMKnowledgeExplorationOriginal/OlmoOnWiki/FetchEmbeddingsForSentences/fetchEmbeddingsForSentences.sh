#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=110G 
#SBATCH --cpus-per-task=1
#SBATCH --time=1:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../../tinyLLMVenvFaithful/bin/activate  

echo "Environment activated"

which python
python --version

echo "start to fetch sentence embeddings"
srun python fetchEmbeddingsForSentences.py
echo "results produced"