#!/bin/bash
#SBATCH --job-name=cf2_gptoss_redact
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/cf2_%j.out
# Second LLM redactor (gpt-oss-120b) + the missing cells of the redactor x attacker grid.
source ~/dp_env.sh
python -c "import vllm, torch, rank_bm25, sentence_transformers; assert torch.cuda.is_available(); print('ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic

# 1. redact the same conversations with gpt-oss, same prompt as the Qwen redactor
POLICY=llm_gptoss MODEL=openai/gpt-oss-120b REVISION=b5c939de8f754692c1647ca79fbf85e8c1e70f8a \
  python redact_llm.py || exit 1

# 2. attack items for the new variant (same item ids as the main run; make_items checks this)
CONV=conversations_llm_gptoss.parquet TAG=_llm_gptoss python make_items.py || exit 1

# 3. all three attackers on the gpt-oss-redacted text
for a in gptoss bm25 qwen; do
  echo "=== attacker $a on llm_gptoss ==="
  ITEMS=attack_items_llm_gptoss.jsonl OUT_TAG=_llm_gptoss ATTACKER=$a python attacker.py || echo "attacker $a on llm_gptoss FAILED"
done

# 4. the missing cell for the Qwen redactor: Qwen attacker
echo "=== attacker qwen on llm ==="
ITEMS=attack_items_llm.jsonl OUT_TAG=_llm ATTACKER=qwen python attacker.py || echo "attacker qwen on llm FAILED"
