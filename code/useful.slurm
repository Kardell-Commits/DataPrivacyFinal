#!/bin/bash
#SBATCH --job-name=usefulness
#SBATCH --account=cs6501s26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/useful_%j.out
# MT-bench-style usefulness: Qwen answers each redacted version, gpt-oss judges (single 1-10 + pairwise vs raw).
source ~/dp_env.sh
python -c "import vllm, torch; assert torch.cuda.is_available(); print('ok')" || exit 1
export HF_HUB_OFFLINE=1
export SYN=/scratch/svf3ct/Data_Privacy/synthetic
export N_ITEMS=${N_ITEMS:-150}
MODE=respond python usefulness.py || exit 1
MODE=judge python usefulness.py || exit 1
MODE=summary python usefulness.py
