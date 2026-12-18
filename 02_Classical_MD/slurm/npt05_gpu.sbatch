#!/bin/bash
#SBATCH --job-name=PeOpgD_npt05
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=logs/PeOpgD_npt05.%j.out
#SBATCH --error=logs/PeOpgD_npt05.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

source /software/amber24/amber24/amber.sh
export OMP_NUM_THREADS=4

"$AMBERHOME/bin/pmemd.cuda" -O \
  -i equilibration/npt05_300K_relay_distang_1ns.in \
  -o equilibration/npt05_300K_relay_distang_1ns.out \
  -p topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop \
  -c equilibration/npt04_300K_relay_distang.rst7 \
  -r equilibration/npt05_300K_relay_distang_1ns.rst7 \
  -x equilibration/npt05_300K_relay_distang_1ns.nc \
  -inf equilibration/npt05_300K_relay_distang_1ns.mdinfo
