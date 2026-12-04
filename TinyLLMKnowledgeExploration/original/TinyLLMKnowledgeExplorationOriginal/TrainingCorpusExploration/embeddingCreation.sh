#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:4 
#SBATCH --ntasks-per-node=8
#SBATCH --mem=600G 
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00

srun ./pyCall.sh