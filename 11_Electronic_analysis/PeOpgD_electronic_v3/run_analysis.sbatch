#!/bin/bash
#SBATCH --job-name=PeOpgD_V3_POP
#SBATCH --array=1-8%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=v3pop.%A_%a.out
#SBATCH --error=v3pop.%A_%a.err
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
VENV=${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}
source "$VENV/bin/activate"; unset PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
printf -v SEG '%02d' "${SLURM_ARRAY_TASK_ID:?}"
MODE=${MODE:-production}
python -u postprocess.py "results_${MODE}_v3" --segment "$SEG" --grid-level "${GRID_LEVEL:-3}" --esp-points "${ESP_POINTS:-48}" --tag "${TAG:-standard}" --retry-failed
