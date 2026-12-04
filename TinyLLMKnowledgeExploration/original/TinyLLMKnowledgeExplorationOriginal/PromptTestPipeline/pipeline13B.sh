#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=02:00:00


source ../../tinyLLMVenv/bin/activate  


# Run your script with arguments
python PromptTestPipeline.py --model allenai/OLMo-2-1124-13B-Instruct --tokens 200