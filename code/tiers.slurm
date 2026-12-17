#!/bin/bash
#SBATCH -A cs6501s26
#SBATCH -p standard
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J tiers
#SBATCH -o logs/tiers_%j.out
#SBATCH -e logs/tiers_%j.err

source ~/dp_env.sh
export OUT=/scratch/svf3ct/Data_Privacy/aggregates/A2iii_llm
python compute_tiers.py
