#!/bin/bash
#SBATCH --job-name=PeOpgD_npt02
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=logs/PeOpgD_npt02.%j.out
#SBATCH --error=logs/PeOpgD_npt02.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

source /software/amber24/amber24/amber.sh
export OMP_NUM_THREADS=4

TOP="topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop"
START="equilibration/npt01_300K_relay5.rst7"
REF="equilibration/heat01b_10to300_relay.rst7"

"$AMBERHOME/bin/pmemd.cuda" -O \
  -i equilibration/npt02_300K_relay1.in \
  -o equilibration/npt02_300K_relay1.out \
  -p "$TOP" \
  -c "$START" \
  -ref "$REF" \
  -r equilibration/npt02_300K_relay1.rst7 \
  -x equilibration/npt02_300K_relay1.nc \
  -inf equilibration/npt02_300K_relay1.mdinfo

"$AMBERHOME/bin/cpptraj" \
  -i analysis/npt02_relay.in \
  > analysis/npt02_relay.log
