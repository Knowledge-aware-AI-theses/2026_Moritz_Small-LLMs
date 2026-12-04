#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=300G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=18:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../tinyLLMVenvFaithful/bin/activate  


echo "Environment activated"

which python
python --version

echo "start to build the annoy index"

python createAnnoy.py 

echo "annoy build finished"