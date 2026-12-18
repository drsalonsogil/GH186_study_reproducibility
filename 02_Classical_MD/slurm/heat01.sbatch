#!/bin/bash
#SBATCH --job-name=PeOpgD_heat01
#SBATCH --nodelist=tryptophane
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/heat01_%j.out
#SBATCH --error=logs/heat01_%j.err

set -euo pipefail

cd /home/santi/PeOpgD
source /software/amber24/amber24/amber.sh

echo "Node: $(hostname)"
echo "GPU:"
nvidia-smi

srun ${AMBERHOME}/bin/pmemd.cuda -O \
  -i equilibration/heat01_10to300.in \
  -o equilibration/heat01_10to300.out \
  -p topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop \
  -c minimization/solvent/min06_unrestrained.rst7 \
  -ref minimization/solvent/min06_unrestrained.rst7 \
  -r equilibration/heat01_10to300.rst7 \
  -x equilibration/heat01_10to300.nc \
  -inf equilibration/heat01_10to300.mdinfo

${AMBERHOME}/bin/cpptraj \
  -i analysis/heat01_relay.in \
  > analysis/heat01_relay.log
