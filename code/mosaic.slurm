#!/bin/bash
#SBATCH --job-name=mosaic
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/mosaic_%j.out
source ~/dp_env.sh
python -c "import vllm, torch, rank_bm25, sentence_transformers; assert torch.cuda.is_available(); print('ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
export SUFFIX=_mosaic
export MODEL=Qwen/Qwen3-32B REVISION=9216db5781bf21249d130ec9da846c4624c16137
# personas_mosaic.jsonl must exist (run on the login node first:  SUFFIX=_mosaic N_PERSONAS=50 SEED=17 python personas.py)
test -f $SYN/personas_mosaic.jsonl || { echo "run personas.py with SUFFIX=_mosaic first"; exit 1; }

python gen_conversations.py || exit 1
python corpus.py || exit 1
python make_items.py || exit 1
unset MODEL REVISION SUFFIX
ATTACKERS=${ATTACKERS:-"gptoss qwen bm25"}
for a in $ATTACKERS; do
  echo "=== attacker $a (mosaic) ==="
  ITEMS=attack_items_mosaic.jsonl OUT_TAG=_mosaic CORPUS=corpus_mosaic.jsonl ATTACKER=$a python attacker.py || echo "attacker $a FAILED"
done
