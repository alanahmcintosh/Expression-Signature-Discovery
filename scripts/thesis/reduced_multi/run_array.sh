#!/bin/bash
#SBATCH --job-name=reduced_multi
#SBATCH --partition=physical
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=3
#SBATCH --output=logs/reduced_multi_%A_%a.out
#SBATCH --error=logs/reduced_multi_%A_%a.err
set -euo pipefail
# Activate your existing myenv before submitting, or put its activation here.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
: "${DATASET:?Set DATASET via sbatch --export}"
: "${WORK_ROOT:?Set WORK_ROOT to the prepared work-root}"
: "${CHUNK_SIZE:=5}"
# Slurm may copy this script into a spool directory; submit REPO_ROOT explicitly.
: "${REPO_ROOT:?Set REPO_ROOT to the absolute repository path}"
Rscript --vanilla "${REPO_ROOT}/scripts/thesis/reduced_multi/run_chunk.R" \
  "${WORK_ROOT}/${DATASET}" "${SLURM_ARRAY_TASK_ID}" "${CHUNK_SIZE}"
