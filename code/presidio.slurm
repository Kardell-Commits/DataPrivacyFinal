#!/bin/bash
#SBATCH -A cs6501s26
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J presidio
#SBATCH -o logs/presidio_%j.out
#SBATCH -e logs/presidio_%j.err

module purge
module load miniforge
source activate presidio

export SAMPLE_FILE=/scratch/svf3ct/Data_Privacy/real_sample/us_english_sample_seed42.parquet
export OUT=/scratch/svf3ct/Data_Privacy/aggregates
export SPACY_MODEL=en_core_web_trf
export TLDEXTRACT_CACHE=/scratch/svf3ct/tldextract_cache
export PYTHONWARNINGS=ignore

python run_presidio.py
