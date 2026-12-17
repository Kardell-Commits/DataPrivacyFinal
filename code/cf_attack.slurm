#!/bin/bash
#SBATCH --job-name=cf_attack
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/cf_attack_%j.out
source ~/dp_env.sh
python -c "import vllm, torch, rank_bm25, sentence_transformers; assert torch.cuda.is_available(); print('ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
POLICIES=${POLICIES:-"wildchat presidio_direct presidio_all llm"}
ATTACKERS=${ATTACKERS:-"gptoss bm25"}
for p in $POLICIES; do
  echo "=== policy $p ==="
  CONV=conversations_$p.parquet TAG=_$p python make_items.py || { echo "items $p FAILED"; continue; }
  for a in $ATTACKERS; do
    echo "--- attacker $a on $p ---"
    ITEMS=attack_items_$p.jsonl OUT_TAG=_$p ATTACKER=$a python attacker.py || echo "attacker $a on $p FAILED"
  done
done
