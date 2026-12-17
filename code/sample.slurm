#!/bin/bash
#SBATCH -A cs6501s26  
#SBATCH -p standard               # CPU partition
#SBATCH -c 4                      # 4 CPU cores
#SBATCH --mem=64G                 # enough for the two-column scan of 4.8M rows
#SBATCH -t 02:00:00               # 2-hour limit
#SBATCH -J wildchat_sample
#SBATCH -o logs/sample_%j.out
#SBATCH -e logs/sample_%j.err

module purge
module load miniforge
source activate wildchat

export WILDCHAT_DIR=/scratch/svf3ct/WildChat4_8M
export OUT="/scratch/svf3ct/Data Privacy/aggregates"
export SAMPLE="/scratch/svf3ct/Data Privacy/real_sample"
export N=10000
export SEED=42

python sample_wildchat.py