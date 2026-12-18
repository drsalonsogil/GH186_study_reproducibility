#!/bin/bash
#SBATCH --job-name=PeOpgD_AIM
#SBATCH --partition=cpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=1-3%3
#SBATCH --output=aim.%A_%a.out
#SBATCH --error=aim.%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
frames=(01_001 06_106 07_125)
frame=${frames[$((SLURM_ARRAY_TASK_ID-1))]}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
n=${LEBEDEV:-302}
case "$n" in 302|770|1202) ;; *) echo 'Invalid LEBEDEV'; exit 2;; esac
command -v critic2
cd "${AIM_ROOT:-aim_selected}/$frame"
test -s embedded.molden
test -s "aim_${n}.cri"
if [[ -e "aim_${n}.cro" ]]; then echo "Output exists; archive it before rerunning"; exit 2; fi
/usr/bin/time -v critic2 "aim_${n}.cri" "aim_${n}.cro"
