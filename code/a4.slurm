#!/bin/bash
#SBATCH --job-name=a4_merge
#SBATCH --account=cs6501s26
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/a4_%j.out
source ~/dp_env.sh
python -c "import pandas, pyarrow; print('pandas', pandas.__version__)" || exit 1
python a4_merge.py
