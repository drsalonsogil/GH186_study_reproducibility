#!/bin/bash
#SBATCH --job-name=PeOpgD_npt03
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=logs/PeOpgD_npt03.%j.out
#SBATCH --error=logs/PeOpgD_npt03.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

source /software/amber24/amber24/amber.sh
export OMP_NUM_THREADS=4

"$AMBERHOME/bin/pmemd.cuda" -O \
  -i equilibration/npt03_300K_relay_flat.in \
  -o equilibration/npt03_300K_relay_flat.out \
  -p topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop \
  -c equilibration/npt01_300K_relay5.rst7 \
  -r equilibration/npt03_300K_relay_flat.rst7 \
  -x equilibration/npt03_300K_relay_flat.nc \
  -inf equilibration/npt03_300K_relay_flat.mdinfo
