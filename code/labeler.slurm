#!/bin/bash
#SBATCH -A cs6501s26
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J llm_label
#SBATCH -o logs/llm_label_%j.out
#SBATCH -e logs/llm_label_%j.err

source ~/dp_env.sh
python -c "import vllm, torch; assert torch.cuda.is_available(); print('vllm', vllm.__version__, 'GPU ok')" || exit 1

export SAMPLE_FILE=/scratch/svf3ct/Data_Privacy/real_sample/us_english_sample_seed42.parquet
export OUT=/scratch/svf3ct/Data_Privacy/aggregates/A2iii_llm
export MODEL=Qwen/Qwen3-32B
export REVISION=9216db5781bf21249d130ec9da846c4624c16137
export MAX_MODEL_LEN=16384
export PIECE_TOKENS=10000
export HF_HUB_OFFLINE=1
# export LIMIT=50

python run_labeler.py
