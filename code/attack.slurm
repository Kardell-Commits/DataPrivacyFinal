#!/bin/bash
#SBATCH --job-name=partb_attack
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/partb_attack_%j.out
source ~/dp_env.sh
python -c "import vllm, torch, rank_bm25, sentence_transformers; assert torch.cuda.is_available(); print('ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
export PILOT=${PILOT:-20}          # sbatch --export=ALL,PILOT=0 attack.slurm  for the full run
ATTACKERS=${ATTACKERS:-"bm25 qwen gptoss"}

python make_items.py || exit 1
for a in $ATTACKERS; do
  echo "=== attacker $a ==="
  ATTACKER=$a python attacker.py || echo "attacker $a FAILED"
done
python score.py
