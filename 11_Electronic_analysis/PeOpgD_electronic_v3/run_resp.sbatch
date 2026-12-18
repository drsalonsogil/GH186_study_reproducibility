#!/bin/bash
#SBATCH --job-name=PeOpgD_RESP
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=resp.%A_%a.out
#SBATCH --error=resp.%A_%a.err
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}/bin/activate"
unset PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u resp_production.py run --out "${RESP_OUT:-results_resp_v1}" --manifest "${RESP_MANIFEST:-manifest.json}" --task "${SLURM_ARRAY_TASK_ID:?}"
