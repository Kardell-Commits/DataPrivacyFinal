#!/bin/bash
#SBATCH --job-name=partb_gen
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/partb_gen_%j.out
source ~/dp_env.sh
python -c "import vllm, torch; assert torch.cuda.is_available(); print('vllm', vllm.__version__, 'GPU ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
export MODEL=Qwen/Qwen3-32B
export REVISION=9216db5781bf21249d130ec9da846c4624c16137
# export LIMIT=20        # uncomment for a quick test

python gen_conversations.py || exit 1

# Check disclosures with the frozen Part A labeler (v1.4) on the synthetic conversations
SAMPLE_FILE=$SYN/conversations.parquet OUT=$SYN/labels MAX_MODEL_LEN=16384 PIECE_TOKENS=10000 GEN_MAX_ITEMS=40 \
  python run_labeler.py || exit 1
OUT=$SYN/labels python compute_tiers.py || exit 1
python check_realized.py
