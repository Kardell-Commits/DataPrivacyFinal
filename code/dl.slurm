#!/bin/bash
#SBATCH --job-name=dl_gptoss
#SBATCH --account=cs6501s26
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/dl_gptoss_%j.out
source ~/dp_env.sh
hf download openai/gpt-oss-120b --exclude "original/*" --exclude "metal/*"
ls /scratch/svf3ct/hf_cache/hub/models--openai--gpt-oss-120b/snapshots/
