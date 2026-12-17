#!/bin/bash
#SBATCH --job-name=partb_corpus
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/partb_corpus_%j.out
source ~/dp_env.sh
python -c "import vllm, torch, rank_bm25, sentence_transformers; assert torch.cuda.is_available(); print('ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
export MODEL=Qwen/Qwen3-32B
export REVISION=9216db5781bf21249d130ec9da846c4624c16137
# export LIMIT_TARGETS=20     # quick test

python corpus.py || exit 1
# build and cache the embeddings, then run one test query
python search.py "software engineer Tucson"
