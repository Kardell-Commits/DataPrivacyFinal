#!/bin/bash
#SBATCH -A cs6501s26
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J llm_validate
#SBATCH -o logs/llm_validate_%j.out
#SBATCH -e logs/llm_validate_%j.err

source ~/dp_env.sh
python -c "import vllm, torch; assert torch.cuda.is_available(); print('vllm', vllm.__version__, 'GPU ok')" || exit 1

export OUT=/scratch/svf3ct/Data_Privacy/aggregates
export MODEL=Qwen/Qwen3-32B
export REVISION=9216db5781bf21249d130ec9da846c4624c16137
export HF_HUB_OFFLINE=1

# MODE=synthpai N=10000 python validate_labeler.py
MODE=gold GOLD_FILE=gold_set.jsonl python validate_labeler.py
