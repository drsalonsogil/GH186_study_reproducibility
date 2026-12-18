#!/bin/bash
#SBATCH --job-name=PeOpgD_NPT07_20ns
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=logs/PeOpgD_NPT07_20ns.%j.out
#SBATCH --error=logs/PeOpgD_NPT07_20ns.%j.err

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"

source /software/amber24/amber24/amber.sh
export OMP_NUM_THREADS=4

"$AMBERHOME/bin/pmemd.cuda" -O \
  -i equilibration/npt07_reactive_hbond_20ns.in \
  -o equilibration/npt07_reactive_hbond_20ns.out \
  -p topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop \
  -c equilibration/npt04_300K_relay_distang.rst7 \
  -r equilibration/npt07_reactive_hbond_20ns.rst7 \
  -x equilibration/npt07_reactive_hbond_20ns.nc \
  -inf equilibration/npt07_reactive_hbond_20ns.mdinfo
