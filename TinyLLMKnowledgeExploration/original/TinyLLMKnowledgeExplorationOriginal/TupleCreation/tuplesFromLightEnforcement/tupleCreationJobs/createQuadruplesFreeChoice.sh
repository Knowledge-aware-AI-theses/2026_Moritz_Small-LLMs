#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=100G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=01:00:00

module load release/25.06
module load CUDA/12.8.0
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../../../materializationVenv/bin/activate  

echo "Environment activated"

export ROOT=$(dirname $(dirname $PWD))

# use existing HF cache in project root
export HF_HOME=$ROOT/hf_home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_HUB_CACHE=$HF_HOME/hub

echo "ROOT = $ROOT"
echo "HF_HOME = $HF_HOME"
ls $HF_HOME


which python
python --version

echo "start the quadruple creation process"

# Tell vLLM to use NCCL for tensor-parallel communication across the 2 H100s
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Avoid tokenizer parallelism warnings — the main process handles tokenisation
export TOKENIZERS_PARALLELISM=false

# Use all 4 CPUs for the ProcessPoolExecutor prompt-building workers
export OMP_NUM_THREADS=1        

python -u ../createQuadruplesFreeChoiceAlt.py\
    --model allenai/OLMo-2-0325-32B-Instruct \
    --input_file_path ../../../MaterializationPipeline/subcrawl_output/facts/finallyDet.jsonl \
    --outputfile_name quadruples/quadruplifiedFactsBabylonSubcrawlLooseFreeChoiceAlt.jsonl \
    --batch_size 64 \
    --tensor_parallel_size 2 \
    --num_cpu_workers 2 \
    --max_new_tokens 512