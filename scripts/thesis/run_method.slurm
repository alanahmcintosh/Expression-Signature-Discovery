#!/bin/bash
#SBATCH --job-name=thesis_method
#SBATCH --partition=physical
#SBATCH --time=100:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=3
#SBATCH --output=logs/thesis_method_%j.out
#SBATCH --error=logs/thesis_method_%j.err
set -euo pipefail
# Activate your existing environment before submission.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
: "${REPO_ROOT:?Absolute repository path required}"
: "${DATA_ROOT:?Parent of ALL, AML, COAD, IBC and OV folders required}"
: "${RUN_ROOT:?New output root required}"
: "${DATASET:?Cohort required}"
: "${METHOD:?Method required}"
python "${REPO_ROOT}/scripts/thesis/run_method.py" \
  --alts "${DATA_ROOT}/${DATASET}/alterations_${DATASET}.csv" \
  --rna "${DATA_ROOT}/${DATASET}/rna_simulated_${DATASET}.csv" \
  --outdir "${RUN_ROOT}/${DATASET}/${METHOD}" \
  --method "${METHOD}" --min-group-n 5 --cpus "${SLURM_CPUS_PER_TASK}"
