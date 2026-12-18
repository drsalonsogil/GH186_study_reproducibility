#!/bin/bash
#SBATCH --job-name=PeOpgD_heat01b
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/PeOpgD_heat01b.%j.out
#SBATCH --error=logs/PeOpgD_heat01b.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

source /software/amber24/amber24/amber.sh

export OMP_NUM_THREADS=4

TOP="topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop"
START="minimization/solvent/min06_unrestrained.rst7"
MDIN="equilibration/heat01b_10to300_relay.in"

echo "============================================================"
echo "PeOpgD heating 10 -> 300 K"
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "============================================================"

nvidia-smi -L

"$AMBERHOME/bin/pmemd.cuda" -O \
    -i "$MDIN" \
    -o equilibration/heat01b_10to300_relay.out \
    -p "$TOP" \
    -c "$START" \
    -ref "$START" \
    -r equilibration/heat01b_10to300_relay.rst7 \
    -x equilibration/heat01b_10to300_relay.nc \
    -inf equilibration/heat01b_10to300_relay.mdinfo

echo
echo "Heating completed."
echo "Analyzing catalytic relay..."

"$AMBERHOME/bin/cpptraj" \
    -i analysis/heat01b_relay.in \
    > analysis/heat01b_relay.log

echo
echo "============================================================"
echo "CATALYTIC RELAY SUMMARY"
echo "============================================================"

for f in \
    analysis/heat01_r1_HA.dat \
    analysis/heat01_r2_HA.dat \
    analysis/heat01_r3_HA.dat
do
    echo
    echo "$f"
    awk '
    NR>1 {
        n++
        x=$2
        sum+=x
        if(n==1 || x<min) min=x
        if(n==1 || x>max) max=x
        if(x>2.5) n25++
        if(x>3.0) n30++
        last=x
    }
    END {
        printf("mean = %.3f A\n",sum/n)
        printf("min  = %.3f A\n",min)
        printf("max  = %.3f A\n",max)
        printf("final= %.3f A\n",last)
        printf(">2.5 A: %d / %d frames\n",n25,n)
        printf(">3.0 A: %d / %d frames\n",n30,n)
    }' "$f"
done

echo
echo "ASH346 syn:"
awk '
NR>1 {
    n++
    x=$2
    a=(x<0 ? -x : x)
    sum+=a
    if(n==1 || a>max) max=a
    if(a>45) n45++
    if(a>90) n90++
    last=x
}
END {
    printf("mean |phi| = %.2f deg\n",sum/n)
    printf("max  |phi| = %.2f deg\n",max)
    printf("final phi  = %.2f deg\n",last)
    printf("|phi| >45 deg: %d / %d frames\n",n45,n)
    printf("|phi| >90 deg: %d / %d frames\n",n90,n)
}' analysis/heat01_ash346_syn.dat

echo
echo "============================================================"
echo "PeOpgD heating finished successfully."
echo "============================================================"
