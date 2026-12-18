#!/bin/bash
#SBATCH --job-name=bcs-train
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=32000
#SBATCH --time=12:00:00
#SBATCH --partition=public-gpu
#SBATCH --output=slurm-%x-%j.out

# usage: sbatch slurm/train.sbatch --preset cross_generator
# the A100 is needed for dinov2-base with six or more llama layers; request it with
#   sbatch --gres=gpu:1,VramPerGpu:70G slurm/train.sbatch --preset gaussian_noise

set -euo pipefail

source "${CONDA_ROOT:-$HOME/miniconda3}/bin/activate" "${BCS_CONDA_ENV:-project}"
export BCS_DATA_ROOT="${BCS_DATA_ROOT:-$HOME/scratch/bcs_refine/DATA}"
export BCS_OUTPUT_DIR="${BCS_OUTPUT_DIR:-$HOME/scratch/bcs_refine/outputs}"
export BCS_CHECKPOINT_DIR="${BCS_CHECKPOINT_DIR:-$HOME/scratch/bcs_refine/checkpoints}"

srun python3 -u main.py "$@"
