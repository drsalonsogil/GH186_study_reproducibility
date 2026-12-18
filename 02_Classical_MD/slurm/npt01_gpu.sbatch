#!/bin/bash
#SBATCH --job-name=PeOpgD_npt01
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=logs/PeOpgD_npt01.%j.out
#SBATCH --error=logs/PeOpgD_npt01.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

source /software/amber24/amber24/amber.sh
export OMP_NUM_THREADS=4

TOP="topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop"
START="equilibration/heat01b_10to300_relay.rst7"
MDIN="equilibration/npt01_300K_relay5.in"

echo "PeOpgD NPT01"
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L

"$AMBERHOME/bin/pmemd.cuda" -O \
  -i "$MDIN" \
  -o equilibration/npt01_300K_relay5.out \
  -p "$TOP" \
  -c "$START" \
  -ref "$START" \
  -r equilibration/npt01_300K_relay5.rst7 \
  -x equilibration/npt01_300K_relay5.nc \
  -inf equilibration/npt01_300K_relay5.mdinfo

echo "NPT completed. Analyzing relay..."

"$AMBERHOME/bin/cpptraj" \
  -i analysis/npt01_relay.in \
  > analysis/npt01_relay.log

echo "NPT01 finished successfully."
