#!/bin/bash
#SBATCH --job-name=bcs-data
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --time=04:00:00
#SBATCH --partition=public-interactive-cpu
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

source "${CONDA_ROOT:-$HOME/miniconda3}/bin/activate" "${BCS_CONDA_ENV:-project}"
export BCS_DATA_ROOT="${BCS_DATA_ROOT:-$HOME/scratch/bcs_refine/DATA}"
# the archive weighs 8 GB, so keep the download cache out of the home directory
export KAGGLEHUB_CACHE="${KAGGLEHUB_CACHE:-$HOME/scratch/bcs_refine/kagglehub}"

srun python3 -u download_dataset.py
