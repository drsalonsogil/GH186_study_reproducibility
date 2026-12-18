#!/bin/bash
#SBATCH --job-name=PeOpgD_npt04
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=logs/PeOpgD_npt04.%j.out
#SBATCH --error=logs/PeOpgD_npt04.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

source /software/amber24/amber24/amber.sh
export OMP_NUM_THREADS=4

"$AMBERHOME/bin/pmemd.cuda" -O \
  -i equilibration/npt04_300K_relay_distang.in \
  -o equilibration/npt04_300K_relay_distang.out \
  -p topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop \
  -c equilibration/npt03_300K_relay_flat.rst7 \
  -r equilibration/npt04_300K_relay_distang.rst7 \
  -x equilibration/npt04_300K_relay_distang.nc \
  -inf equilibration/npt04_300K_relay_distang.mdinfo
