#!/bin/bash
#SBATCH --job-name=mosaic2
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/mosaic2_%j.out
source ~/dp_env.sh
python -c "import vllm, torch, rank_bm25, sentence_transformers; assert torch.cuda.is_available(); print('ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
test -f $SYN/personas_mosaic2.jsonl || { echo "run personas.py with SUFFIX=_mosaic2 first"; exit 1; }

# 1. generate the 150 new personas' conversations and add their pages + decoys to the mosaic corpus
MODEL=Qwen/Qwen3-32B REVISION=9216db5781bf21249d130ec9da846c4624c16137 SUFFIX=_mosaic2 \
  python gen_conversations.py || exit 1
MODEL=Qwen/Qwen3-32B REVISION=9216db5781bf21249d130ec9da846c4624c16137 SUFFIX=_mosaic2 BASE_SUFFIX=_mosaic \
  python corpus.py || exit 1

# 2. pool all 200 mosaic personas and attack them against the one combined corpus
python combine_mosaic.py || exit 1
SUFFIX=_mosaicall python make_items.py || exit 1
ATTACKERS=${ATTACKERS:-"gptoss qwen bm25"}
for a in $ATTACKERS; do
  echo "=== attacker $a (mosaic, 200 personas) ==="
  ITEMS=attack_items_mosaicall.jsonl OUT_TAG=_mosaicall CORPUS=corpus_mosaic2.jsonl ATTACKER=$a python attacker.py \
    || echo "attacker $a FAILED"
done
