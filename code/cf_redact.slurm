#!/bin/bash
#SBATCH --job-name=cf_redact
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/cf_redact_%j.out
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
export HF_HUB_OFFLINE=1

# 1. Presidio policies (Presidio environment: copy the activation lines from presidio.slurm if yours differ)
module purge; module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ${PRESIDIO_ENV:-presidio}
python -c "import presidio_analyzer, spacy; spacy.load('en_core_web_trf'); print('presidio ok')" || exit 1
python redact.py || exit 1
conda deactivate

# 2. LLM redactor (vLLM environment)
source ~/dp_env.sh
python -c "import vllm, torch; assert torch.cuda.is_available(); print('vllm ok')" || exit 1
python redact_llm.py
