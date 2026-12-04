#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:4 
#SBATCH --ntasks-per-node=8
#SBATCH --mem=600G 
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../../tinyLLMVenvFaithful/bin/activate  

echo "Environment activated"

which python
python --version

echo "start to calculate the labels"
srun python ClusterWiki.py
echo "DBs finished"